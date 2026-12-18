"""Train a matched pair from native 5k to 10k after the clean qualification."""

import argparse
import fcntl
import json
import os
from pathlib import Path

import torch

from v6.data import Windows
from v33.common import SHARED, allocation, digest, now, sha, write
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v84_head_fit.checkpoint import cpu_copy
from v92_checkpoint_io.checkpoint import load, save
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v121_adapter_interpolation import evaluation as reference
from v137_event_waypoint.train import capacity as existing_capacity

from .qualify import ARMS, BASE, NEXT_UPDATES, PLAN as SMOKE_PLAN, START, assert_training_allowed, checked, initialize, read, step, validate
from .storage_retirement import action_protection_credit


OUT = BASE / 'production'
PLAN = OUT / 'plan.json'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v143_spatial_grasp_policy'
TRAIN_BYTES_PER_ARM = 225_000_000
EVAL_BYTES_PER_ARM = 475_000_000
END = START + NEXT_UPDATES
MILESTONES = (7500, END)


def capacity():
    # Reuse the latest project-wide scan and reservations, including v137.
    previous = existing_capacity()
    credit = action_protection_credit()
    remaining = {
        arm: {part: max(0, reserve - used_bytes(ASSETS / arm / part))
              for part, reserve in (('training', TRAIN_BYTES_PER_ARM), ('evaluation', EVAL_BYTES_PER_ARM))}
        for arm in ARMS
    }
    projected = previous['projected_bytes'] - credit['unused_bytes'] + sum(sum(r.values()) for r in remaining.values())
    return dict(utc=now(), project_limit=reference.CAP, projected_bytes=projected, remaining=remaining,
                previous=previous, completed_v123_reservation_credit=credit, admitted=projected <= reference.CAP)


def freeze():
    assert not PLAN.exists()
    smoke = checked()
    verification = read(BASE / 'verification_submission.json')
    vjob = verification['verification_CPU_job']
    assert observe(vjob) == ('COMPLETED', '0:0')
    assert sha(BASE / 'verify.py') == verification['verifier_sha256']
    proof_path = BASE / 'verified_qualification.json'
    proof = read(proof_path)
    assert proof['job'] == verification['GPU_qualification_job'] and proof['qualification_verified']
    assert proof['new_rollouts'] == 0 and all(sha(k) == v for k, v in proof['source_sha256'].items())
    if not proof['eligible_for_capacity_admission']:
        write(OUT / 'admission_status.json', dict(utc=now(), status='clean_qualification_requires_review', evidence_sha256=sha(proof_path)))
        return False
    raw_path = BASE / f"GPU_{proof['job']}/completed.json"
    raw = read(raw_path)
    assert raw['identity_sha256'] == smoke['identity_sha256'] and len(smoke['schedule']) == NEXT_UPDATES
    manifest, protocol = reference.checked()
    assert smoke['native_sha256'] == manifest['historical_native_sha256']
    with storage_snapshot_lock():
        space = capacity()
        write(OUT / 'capacity.json', space)
        if not space['admitted']:
            write(OUT / 'admission_status.json', dict(utc=now(), status='storage_wait', projected=space['projected_bytes']))
            return False
        files = (Path(__file__), BASE / 'storage_retirement.py', BASE / 'TRAIN_GPU.sbatch', BASE / 'GPU_ENV.sh', BASE / 'qualify.py', SMOKE_PLAN, proof_path,
                 raw_path, reference.MANIFEST)
        plan = dict(utc=now(), clean_train_only=True, original_action_and_video_losses=True,
                    start=START, end=END, weight=raw['allocated_aux_weight'], arms=ARMS,
                    native_sha256=smoke['native_sha256'], qualification=str(raw_path),
                    case_ids=manifest['case_ids'], protocol=protocol['identity_sha256'],
                    checkpoints=list(MILESTONES), capacity_sha256=sha(OUT / 'capacity.json'),
                    sources={str(p): sha(p) for p in files})
        plan['identity_sha256'] = digest(plan)
        write(PLAN, plan)
    return True


def production_plan():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(k) == v for k, v in p['sources'].items())
    assert p['clean_train_only'] and p['start'] == START and p['end'] == END
    return p


def checkpoint(rt, head, opt, head_opt, train, p, arm, out, point, validation_path):
    model_hash = fingerprint(rt.model)
    auxiliary = dict(parameters=cpu_copy(head.state_dict()), optimizer=cpu_copy(head_opt.state_dict()), step=point)
    with storage_snapshot_lock():
        space = capacity()
        write(out / f'capacity_{point}.json', space)
        assert space['admitted'], space['projected_bytes']
        target = ASSETS / arm / 'training'
        target.mkdir(parents=True, exist_ok=True)
        cp = save(target / f'step_{point}.pt.gz', rt, opt, point, train.coverage_report(), p)
        head_path = target / f'auxiliary_{point}.pt'
        with head_path.open('xb') as stream:
            torch.save(auxiliary, stream)
        assert used_bytes(target) <= TRAIN_BYTES_PER_ARM
    saved = load(cp, rt, p, opt)
    assert saved['step'] == point and fingerprint(rt.model) == model_hash
    assert same_values(auxiliary, torch.load(head_path, map_location='cpu', weights_only=True))
    return dict(step=point, receipt=cp, fingerprint=model_hash, auxiliary=str(head_path), auxiliary_sha256=sha(head_path),
                validation=str(validation_path), validation_sha256=sha(validation_path), restored_exact=True)


def run(arm):
    device = allocation()
    assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p, smoke = production_plan(), checked()
    qualification = read(Path(p['qualification']))
    out = OUT / arm / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir(parents=True)
    rt, head, opt, head_opt = initialize(out / 'runtime', smoke)
    assert validate(rt, head, smoke) == qualification['initial']
    expected_prefix = qualification['results'][arm]['updates']
    train = Windows('train')
    milestones = []
    with (out / 'updates.jsonl').open('x', buffering=1) as stream:
        for i, row in enumerate(smoke['schedule']):
            assigned = train.at(row['window'])
            inspect = i < len(expected_prefix) and expected_prefix[i]['gradient'] is not None
            update = step(rt, head, opt, head_opt, assigned, row, p['weight'], arm == 'aligned', inspect)
            if i < len(expected_prefix):
                assert update == expected_prefix[i], (arm, row['index'], 'qualification replay mismatch')
            stream.write(json.dumps(update) + '\n')
            point = update['step']
            if point % 100 == 0:
                write(out / 'progress.json', dict(utc=now(), arm=arm, step=point))
                print('GRASP_MAP_TRAIN', arm, point, update['action'], update['auxiliary'], flush=True)
            if point in MILESTONES:
                path = out / f'validation_{point}.json'
                write(path, validate(rt, head, smoke))
                milestones.append(checkpoint(rt, head, opt, head_opt, train, p, arm, out, point, path))
    coverage = train.coverage_report()
    assert coverage['unique_episodes'] == 308 and coverage['split'] == 'train' and rt.teacher is None
    write(out / 'completed.json', dict(utc=now(), node=device['NodeList'], status='complete_clean_grasp_alignment_training',
          arm=arm, identity_sha256=p['identity_sha256'], coverage=coverage, new_updates=NEXT_UPDATES, checkpoints=milestones,
          qualification_prefix_reproduced=len(expected_prefix), updates_sha256=sha(out / 'updates.jsonl'),
          plus_training_windows=0, rollouts=0))


def dispatch():
    assert_training_allowed()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not PLAN.exists() and not freeze():
            return
        p = production_plan()
        receipt = OUT / 'submission.json'
        record = read(receipt) if receipt.exists() else dict(plan=p['identity_sha256'], jobs={})
        assert record['plan'] == p['identity_sha256']
        for arm in ARMS:
            if arm in record['jobs']:
                continue
            job = submit(['--time-min=02:15:00', str(BASE / 'TRAIN_GPU.sbatch'), arm])
            if job is None:
                write(OUT / 'admission_status.json', dict(utc=now(), status='slurm_submission_wait', arm=arm))
                return
            record['jobs'][arm] = job
            write(receipt, record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS)
    arm = parser.parse_args().arm
    dispatch() if arm is None else run(arm)
