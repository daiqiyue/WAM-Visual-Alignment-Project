"""Continue the native policy with a frozen, position-query-free wrist target."""

from argparse import ArgumentParser
from collections import defaultdict
import fcntl
import json
import os
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from v33.common import SHARED, allocation, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v121_adapter_interpolation import evaluation as reference
from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
from v177_cross_view_action_alignment.production import LAST, START, native, schedule
from v180_dense_wrist_policy.production import capacity as ongoing_capacity
from v182_joint_object_localization.audit import match, two_peaks
from v183_wrist_object_alignment import qualify


BASE = Path(__file__).resolve().parent
OUT = BASE / 'production'
PLAN = OUT / 'plan.json'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v184_query_free_wrist_policy'
ARM = 'query_free_wrist_alignment'
read = qualify.read
CONSENSUS = BASE.parent / 'v163_correspondence_consensus' / 'evaluation' / 'completed_storage_readback.json'


def capacity():
    base = ongoing_capacity()
    proof = read(CONSENSUS)
    assert proof['original_files_preserved'] and proof['all_terminal_verified']
    assert all(sha(path) == h for path, h in proof['source_sha256'].items())
    assert all(observe(job) == ('COMPLETED', '0:0') for job in proof['writers'])
    existing = used_bytes(SHARED / 'assets/cosmos_visual_alignment/v163_correspondence_consensus')
    credit = max(0, proof['original_reservation_bytes'] - existing)
    assert credit <= proof['remaining_bytes_eligible_for_future_capacity_credit']
    own = {part: max(0, limit - used_bytes(ASSETS / part)) for part, limit in (('training', TRAIN_BYTES), ('evaluation', EVAL_BYTES))}
    projected = base['projected_bytes'] - credit + sum(own.values())
    return dict(utc=now(), cap=base['cap'], projected_bytes=projected, admitted=projected <= base['cap'],
                existing_with_ongoing_experiments=base, own=own, completed_consensus_unused_bytes=credit)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert p['original_clean_only'] and all(sha(f) == h for f, h in p['sources'].items())
    return p


def clean_contract(history, source):
    rows = source['rows']
    train_episodes = {r['window']['episode_index'] for r in rows['train']}
    val_episodes = {r['window']['episode_index'] for r in rows['validation']}
    assert source['original_clean_only'] and not train_episodes & val_episodes
    assert len(train_episodes) == 179 and len(val_episodes) == 40
    assert len(rows['train']) == 1022 and len(rows['validation']) == 233
    actual = schedule(history, rows['train'])
    assert len(actual) == 5000 and sum(r['label'] is not None for r in actual) == 1250
    assert {r['label']['window']['episode_index'] for r in actual if r['label']} == train_episodes
    assert not ({r['window']['episode_index'] for r in actual} & val_episodes)
    return actual


def admit():
    native.assert_training_allowed()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not PLAN.exists() and not (OUT / 'submission.json').exists()
        verified_path = qualify.BASE / 'verified.json'
        verification = read(verified_path)
        submitted_path = qualify.BASE / 'submission.json'
        dependency = read(submitted_path)
        job = verification['job']
        assert job == dependency['qualification']
        assert observe(job) == observe(dependency['audit']) == ('COMPLETED', '0:0')
        proof = qualify.BASE / f'GPU_{job}' / 'completed.json'
        model = proof.with_name('wrist_readout.npz')
        assert sha(proof) == verification['qualification_sha256'] and sha(model) == verification['frozen_readout_sha256']
        assert verification['val_reproduced'] == 233 and verification['direct_wrist_only'] and verification['calibration'] > 0
        assert min(verification['video_lora_norm_range']) > 0 and verification['policy_updates'] == verification['new_rollouts'] == 0
        qualification = qualify.checked()
        labels = read(qualification['clean_source'])
        history = read(native.HISTORICAL)
        cases, protocol = reference.checked()
        assert history['training_clean_only'] and history['protocol'] == protocol['identity_sha256']
        paths = (Path(__file__), BASE / 'development.py', BASE / 'TRAIN_GPU.sbatch', BASE / 'DEVELOPMENT_GPU.sbatch',
                 native.HISTORICAL, Path(native.__file__), qualify.PLAN, verified_path, submitted_path, proof, model,
                 reference.MANIFEST, Path(qualification['clean_source']), Path(qualify.__file__), CONSENSUS)
        plan = dict(utc=now(), matched_schedule=clean_contract(history, labels), base_sha=history['initial_native_5k_sha256'],
                    control=history['control'], supervisor=str(model), calibration=verification['calibration'],
                    clean_pairs=qualification['clean_source'], validation=native.native_plan()['validation_indices'],
                    cases=cases['case_ids'], protocol=protocol['identity_sha256'], original_clean_only=True,
                    sources={str(p): sha(p) for p in paths})
        with storage_snapshot_lock():
            space = capacity()
            write(OUT / 'capacity_at_admission.json', space)
            if not space['admitted']:
                write(OUT / 'admission.json', dict(status='capacity_not_admitted', use=space['projected_bytes']))
                return
            plan['identity_sha256'] = digest(plan)
            write(PLAN, plan)
            job = submit([str(BASE / 'TRAIN_GPU.sbatch')])
            assert job
            write(OUT / 'submission.json', dict(utc=now(), training_job=job, plan=plan['identity_sha256']))


def fitted_readout(path, tasks):
    with np.load(path, allow_pickle=False) as archive:
        return {task: tuple(tuple(archive[f'{task}_{name}_{i}'] for i in range(4)) for name in ('prior', 'residual'))
                for task in tasks}


def auxiliary(memory, item, row, unused, projection, fitted):
    window = row['window']
    return qualify.auxiliary(memory, item['current'].proprio, row, projection, fitted[window['task_index']])


def validate(policy, plan, labels, projection, fitted):
    import torch

    ds = native.Windows('validation')
    actions, locations = [], []
    errors_by_episode = defaultdict(list)
    policy.model.eval()
    with torch.no_grad():
        for i in plan['validation']:
            item = ds.get(i)
            predicted = native.normalized_actions(policy.predict_action(item['current'], 168000 + i), policy.adapter.stats)
            error = np.abs(predicted[:, :6] - item['actions'][:, :6])
            mask = item['action_mask'][:, :6].astype(bool)
            actions.append(dict(key=item['key'], mae=float(error[mask].mean()), first_four=float(error[:4][mask[:4]].mean())))
        for row in labels:
            w = row['window']
            item = ds.at(w)
            memory = native.current(policy, item, 176000 + 10000 * w['episode_index'] + w['frame'])
            values = qualify.scores(memory, item['current'].proprio, projection, fitted[w['task_index']]).cpu().numpy()
            predicted = two_peaks(values)
            target = (np.asarray(row['centers'])[:, 1, :] + .5) / 256.
            errors = match(predicted, target)
            errors_by_episode[w['episode_index']].extend(errors.tolist())
            locations.append(dict(window=w, prediction=predicted.tolist(), pixels=errors.tolist()))
    hits = sum(v <= 256 / 14 for errors in errors_by_episode.values() for v in errors)
    return dict(action=actions, motion=locations, action_mae=mean(r['mae'] for r in actions),
                first_four=mean(r['first_four'] for r in actions), clean_correspondence_accuracy=hits / (2 * len(locations)),
                clean_episode_macro_px=mean(mean(values) for values in errors_by_episode.values()))


def train():
    import gc
    import torch

    from v34.verify_training import same_values
    from v92_checkpoint_io.checkpoint import load, save
    from v98_native_relation_qualification.qualify import state
    from v104_action_key_runtime.runtime import Runtime as ControlRuntime
    from v107_action_key_main.common import plan as control_plan

    device = allocation()
    native.assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    job = os.environ['SLURM_JOB_ID']
    out = OUT / f'GPU_{job}'
    out.mkdir()
    labels = read(p['clean_pairs'])['rows']['validation']
    fitted = fitted_readout(p['supervisor'], sorted({r['window']['task_index'] for r in labels}))
    projection = torch.randn((2048, qualify.source.FEATURE_WIDTH), generator=torch.Generator().manual_seed(qualify.source.PROJECTION_SEED)).cuda() / qualify.source.FEATURE_WIDTH ** .5
    baseline = ControlRuntime(out / 'matched_runtime', 'none', inference=True)
    assert load(p['control']['receipt'], baseline, control_plan())['step'] == LAST
    assert native.fingerprint(baseline.model) == p['control']['parameter_sha256']
    reference_path = out / 'validation_matched_native_10000.json'
    write(reference_path, validate(baseline, p, labels, projection, fitted))
    del baseline
    gc.collect()
    torch.cuda.empty_cache()
    policy = native.restore(out / 'runtime', native.native_plan())
    init, cp = native.pinned_model('none')
    opt = native.optimizer(policy)
    assert cp['sha256'] == p['base_sha'] and load(cp['receipt'], policy, init, opt)['step'] == START and policy.teacher is None
    ds = native.Windows('train')
    trace = out / 'updates.jsonl'
    gradient = None
    with patch.multiple(native, auxiliary=auxiliary, assert_current=qualify.direct_wrist), trace.open('x', buffering=1) as stream:
        for row in p['matched_schedule']:
            entry = native.update(policy, opt, ds, row, p['calibration'], None, projection, fitted, gradient is None)
            gradient = gradient or entry['gradient']
            stream.write(json.dumps(entry) + '\n')
            if entry['step'] % 100 == 0:
                print('QUERY_FREE_WRIST_ACTUAL_UPDATES', entry['step'], flush=True)
            if entry['step'] in (7500, LAST):
                write(out / f'validation_{entry["step"]}.json', validate(policy, p, labels, projection, fitted))
    coverage = ds.coverage_report()
    assert coverage['split'] == 'train' and coverage['unique_episodes'] == 308 and gradient['video_lora_gradient'] > 0
    with storage_snapshot_lock():
        room = capacity()
        write(out / 'capacity_at_save.json', room)
        assert room['admitted']
        checkpoint = save(ASSETS / 'training' / 'checkpoint_10000.pt.gz', policy, opt, LAST, coverage, p)
        assert checkpoint['bytes'] <= TRAIN_BYTES
    sample = native.Windows('validation').get(0)['current']
    action = policy.predict_action(sample, 19)
    original = state(policy, opt)
    with torch.no_grad():
        next(param for param in policy.model.parameters() if param.requires_grad).add_(.01)
        next(iter(opt.state.values()))['exp_avg'].add_(.02)
        torch.rand(3, device='cuda')
    assert load(checkpoint, policy, p, opt)['step'] == LAST and same_values(state(policy, opt), original)
    assert np.array_equal(action, policy.predict_action(sample, 19)) and len(policy.model.action_model.routing_trace) == 32
    result_path = out / f'validation_{LAST}.json'
    control, candidate = read(reference_path), read(result_path)
    assert [r['key'] for r in control['action']] == [r['key'] for r in candidate['action']]
    assert [r['window'] for r in control['motion']] == [r['window'] for r in candidate['motion']]
    comparison = out / 'comparison_clean.json'
    metrics = ('action_mae', 'first_four', 'clean_correspondence_accuracy', 'clean_episode_macro_px')
    write(comparison, dict(control_sha256=sha(reference_path), candidates_sha256=sha(result_path),
                           metrics={key: [control[key], candidate[key]] for key in metrics}))
    point = dict(step=LAST, receipt=checkpoint, full_restore_exact=True, fingerprint=native.fingerprint(policy.model),
                 validation=str(result_path), validation_sha256=sha(result_path))
    write(out / 'completed.json', dict(utc=now(), job=job, node=device['NodeList'], plan=p['identity_sha256'],
          new_updates=LAST - START, coverage=coverage, gradient=gradient, updates_sha256=sha(trace), point=point,
          matched_validation=str(reference_path), comparison=str(comparison), comparison_sha256=sha(comparison),
          no_teacher_in_policy=True, original_clean_only=True, new_rollouts=0))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true')
    args = parser.parse_args()
    train() if args.train else admit()
