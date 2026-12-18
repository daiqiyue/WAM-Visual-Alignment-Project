"""Train and retain the matched pair only after actual short-run qualification."""

from argparse import ArgumentParser
import fcntl
import json
import os
from pathlib import Path

import numpy as np
import torch

from v6.data import Windows
from v33.common import allocation, digest, now, sha, write
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load, save
from v98_native_relation_qualification.qualify import state
from v98_native_relation_qualification.runtime import optimizer
from v100_native_relation_evaluation.inference import pinned_model
from v107_action_key_main.common import assert_training_allowed
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v121_adapter_interpolation import evaluation as reference
from v124_future_noise_medoid.screen import checked as native_plan, restore

from .capacity import ASSETS, CHECKPOINT_BYTES, measure
from .qualify import ARMS, BASE, FULL_STEPS, PLAN as SHORT, START, STEPS, probe, raw_weights, read, update, validate


OUT = BASE / 'production'
PLAN = OUT / 'plan.json'
END = START + FULL_STEPS


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k,v in p.items() if k != 'identity_sha256'})
    assert p['only_clean'] and all(sha(k) == v for k,v in p['sources'].items())
    return p


def qualify_and_lock():
    jobs = read(BASE / 'submission.json')
    assert observe(jobs['verify_CPU']) == ('COMPLETED', '0:0')
    verdict_path = BASE / 'verified.json'
    verdict = read(verdict_path)
    if not verdict['qualification_passed']:
        write(OUT / 'admission_status.json', dict(utc=now(), status='short_run_not_qualified', proof=sha(verdict_path)))
        return False
    assert verdict['job'] == jobs['GPU'] and not verdict['new_rollouts']
    small = BASE / f"GPU_{jobs['GPU']}"
    short = read(SHORT)
    completed = read(small / 'completed.json')
    assert sha(small / 'completed.json') == verdict['source_sha256'] and completed['plan'] == short['identity_sha256']
    assert completed['updates_per_arm'] == STEPS
    initial = small / 'initial.json'
    traces = {arm: small / f'{arm}.jsonl' for arm in ARMS}
    assert all(sha(path) == completed['results'][arm]['trace'] for arm,path in traces.items())
    manifest, protocol = reference.checked()
    assert short['native_sha256'] == manifest['historical_native_sha256']
    with storage_snapshot_lock():
        disk = measure()
        proof = OUT / 'capacity.json'
        write(proof, disk)
        if not disk['admitted']:
            write(OUT / 'admission_status.json', dict(utc=now(), status='shared_capacity_not_admitted', projected=disk['projected_bytes']))
            return False
        sources = (Path(__file__), SHORT, verdict_path, small / 'completed.json', initial, *traces.values(), proof,
                   BASE / 'capacity.py', BASE / 'TRAIN_GPU.sbatch', BASE / 'development.py',
                   BASE / 'DEVELOPMENT_GPU.sbatch', reference.MANIFEST)
        source_hashes = dict(short['sources'], **{str(path): sha(path) for path in sources})
        p = dict(utc=now(), only_clean=True, base=short['native_sha256'], scale=read(initial)['scale'],
                 initial=str(initial), traces={k:str(v) for k,v in traces.items()}, end=END, steps=FULL_STEPS,
                 protocol=protocol['identity_sha256'], cases=manifest['case_ids'], sources=source_hashes)
        p['identity_sha256'] = digest(p)
        write(PLAN, p)
    return True


def dispatch():
    assert_training_allowed()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not PLAN.exists() and not qualify_and_lock():
            return
        p = checked()
        receipt = OUT / 'submission.json'
        dispatch = read(receipt) if receipt.exists() else dict(utc=now(), plan=p['identity_sha256'], jobs={})
        assert dispatch['plan'] == p['identity_sha256']
        for arm in ARMS:
            if arm in dispatch['jobs']:
                continue
            job = submit([str(BASE / 'TRAIN_GPU.sbatch'), arm])
            assert job is not None, 'Slurm submit limit temporarily prevents the second matched arm'
            dispatch['jobs'][arm] = job
            write(receipt, dispatch)


def run(arm):
    device = allocation()
    assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p, short = checked(), read(SHORT)
    out = OUT / arm / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir(parents=True)
    rt = restore(out / 'runtime', native_plan())
    base, cp = pinned_model('none')
    assert cp['sha256'] == p['base'] and rt.teacher is None
    opt = optimizer(rt)
    assert load(cp['receipt'], rt, base, opt)['step'] == START
    initial = fingerprint(rt.model)
    rt.model.eval()
    region = read(probe.PLAN)
    geom, _, vis = probe.features(rt, region['rows']['train'], 'train')
    labels = np.stack([probe.target(r['points']) for r in region['rows']['train']])
    weights = raw_weights(np.concatenate((geom,vis), axis=-1), labels)
    projection = torch.randn((2048,24), generator=torch.Generator().manual_seed(15701)).cuda()/24**.5
    head = projection, torch.as_tensor(weights, dtype=torch.float32, device='cuda')
    assert fingerprint(rt.model) == initial
    assert validate(rt, short, head) == read(p['initial'])['validation']
    assert load(cp['receipt'], rt, base, opt)['step'] == START
    proof = [json.loads(line) for line in Path(p['traces'][arm]).read_text().splitlines()]
    assert len(proof) == STEPS
    data = Windows('train')
    logpath = out / 'updates.jsonl'
    with logpath.open('x', buffering=1) as stream:
        for i, row in enumerate(short['schedule']):
            inspect = i < STEPS and proof[i]['gradient'] is not None
            actual = update(rt, opt, data, row, head, p['scale'] if arm == 'aligned' else 0., inspect)
            if i < STEPS:
                assert actual == proof[i], (arm, actual['step'])
            stream.write(json.dumps(actual) + '\n')
            step = actual['step']
            if step == START+1 or step % 100 == 0:
                print('CARRIED_REGION_LONG_UPDATES', arm, step, flush=True)
            if step in (7500, END):
                write(out / f'validation_{step}.json', validate(rt, short, head))
    coverage = data.coverage_report()
    assert coverage['unique_episodes'] == 308 and coverage['split'] == 'train'
    with storage_snapshot_lock():
        disk = measure()
        write(out / 'capacity_at_save.json', disk)
        assert disk['admitted']
        path = ASSETS / arm / 'training' / 'checkpoint_10000.pt.gz'
        checkpoint = save(path, rt, opt, END, coverage, p)
        assert checkpoint['bytes'] <= CHECKPOINT_BYTES
    obs = Windows('validation').get(0)['current']
    action, original = rt.predict_action(obs, 7), state(rt, opt)
    with torch.no_grad():
        next(v for v in rt.model.parameters() if v.requires_grad).add_(.01)
        next(iter(opt.state.values()))['exp_avg'].add_(.02)
        torch.rand(3, device='cuda')
    assert load(checkpoint, rt, p, opt)['step'] == END
    assert same_values(state(rt,opt), original) and np.array_equal(rt.predict_action(obs,7), action)
    assert len(rt.model.action_model.routing_trace) == 32
    final = out / f'validation_{END}.json'
    point = dict(step=END, receipt=checkpoint, fingerprint=fingerprint(rt.model), full_restore_exact=True,
                 validation=str(final), validation_sha256=sha(final))
    write(out / 'completed.json', dict(utc=now(), job=os.environ['SLURM_JOB_ID'], arm=arm, node=device['NodeList'],
          plan=p['identity_sha256'], new_updates=FULL_STEPS, exact_qualification_prefix=STEPS, coverage=coverage,
          frozen_readout_never_in_policy=True, new_rollouts=0, updates_sha256=sha(logpath), point=point))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS)
    arm = parser.parse_args().arm
    dispatch() if arm is None else run(arm)
