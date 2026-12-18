"""Train the native policy to ground its first query in the next moving object."""

from argparse import ArgumentParser
from collections import defaultdict
import fcntl
import json
import os
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v121_adapter_interpolation import evaluation as reference
from v177_cross_view_action_alignment.production import START, LAST, native, schedule
from v188_inference_grounded_policy import production as previous
from v189_action_attention_intent import probe as intent

from .storage import ASSETS, BASE, EVAL_BYTES, GATED, GRASP, TRAIN_BYTES, capacity, read


OUT = BASE / 'production'
PLAN = OUT / 'plan.json'
ARM = 'wrist_motion_choice_grounding'


def clean_contract(history, paired):
    assert history['training_clean_only'] and paired['original_clean_only']
    train, validation = (paired['rows'][k] for k in ('train', 'validation'))
    taken, held = ({r['window']['episode_index'] for r in part} for part in (train, validation))
    assert (len(train), len(validation), len(taken), len(held)) == (457, 107, 131, 30)
    assert not taken & held
    fixed = schedule(history, train)
    assert len(fixed) == LAST - START and sum(x['label'] is not None for x in fixed) == 1250
    assert not {r['window']['episode_index'] for r in fixed} & held
    assert {r['label']['window']['episode_index'] for r in fixed if r['label']} == taken
    return fixed


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert p['original_clean_only'] and all(sha(path) == h for path, h in p['sources'].items())
    return p


def admit():
    native.assert_training_allowed()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT / 'submit.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not PLAN.exists() and not (OUT / 'submission.json').exists()
        evidence = intent.BASE / 'verified.json'
        qualification = read(evidence)
        jobs = read(intent.BASE / 'submission.json')
        assert observe(jobs['readout']) == observe(jobs['audit']) == ('COMPLETED', '0:0')
        proof = intent.BASE / f"GPU_{jobs['readout']}" / 'completed.json'
        assert qualification['job'] == jobs['readout'] and sha(proof) == qualification['source_sha256']
        assert qualification['direct_current_wrist'] and all(min(x) > 0 for x in qualification['gradients'].values())
        original = intent.checked()
        store = previous.checked()
        history = read(native.HISTORICAL)
        manifest, protocol = reference.checked()
        assert history['initial_native_5k_sha256'] == store['base_sha'] == original['checkpoint_sha256']
        assert history['protocol'] == store['protocol'] == protocol['identity_sha256']
        forecast = Path(store['capacity_forecast'])
        paths = (Path(__file__), BASE / 'storage.py', BASE / 'development.py', BASE / 'TRAIN_GPU.sbatch',
                 BASE / 'DEVELOPMENT_GPU.sbatch', Path(previous.__file__), previous.PLAN, intent.PLAN, evidence, proof,
                 Path(intent.__file__), Path(intent.first.__file__), Path(original['labels']), native.HISTORICAL,
                 reference.MANIFEST, forecast, GRASP, GATED)
        p = dict(utc=now(), original_clean_only=True, matched_schedule=clean_contract(history, read(original['labels'])),
                 clean_pairs=original['labels'], base_sha=store['base_sha'], control=history['control'],
                 calibration=store['calibration'], validation=native.native_plan()['validation_indices'],
                 cases=manifest['case_ids'], protocol=protocol['identity_sha256'], capacity_forecast=str(forecast),
                 sources={str(path): sha(path) for path in paths})
        with storage_snapshot_lock():
            fit = capacity(forecast)
            write(OUT / 'capacity_at_admission.json', fit)
            if not fit['admitted']:
                write(OUT / 'admission.json', dict(utc=now(), status='training_capacity_not_admitted', bytes=fit['projected_bytes']))
                return
            p['identity_sha256'] = digest(p)
            write(PLAN, p)
            job = submit(['--dependency=afterok:' + os.environ['SLURM_JOB_ID'], '--kill-on-invalid-dep=yes', str(BASE / 'TRAIN_GPU.sbatch')])
            assert job
            write(OUT / 'submission.json', dict(utc=now(), training_job=job, plan=p['identity_sha256']))
            print(job, flush=True)


def objective(runtime, current, label, seed):
    hidden, meta = runtime.action_conditioning_pass(current, seed)
    assert not meta['GT_future_in_condition'] and meta['camera_order'] == ['external', 'wrist']
    memory = runtime.memories(hidden, current)
    q, k = intent.first.first_from_noise(runtime, current, memory, seed)
    d = intent.spatial.wrist_log_distribution(q, k, intent.spatial.first_reader(runtime).heads)
    return intent.loss(d, intent.support(label), int(label['second_moves'])), memory[0]


def validate(runtime, p, labels):
    import torch

    ds = native.Windows('validation')
    actions, motion = [], []
    episodes = defaultdict(list)
    reader = intent.spatial.first_reader(runtime)
    runtime.model.eval()
    with torch.no_grad():
        for index in p['validation']:
            sample = ds.get(index)
            pred = native.normalized_actions(runtime.predict_action(sample['current'], 168000 + index), runtime.adapter.stats)
            diff = np.abs(pred[:, :6] - sample['actions'][:, :6])
            mask = sample['action_mask'][:, :6].astype(bool)
            actions.append(dict(key=sample['key'], mae=float(diff[mask].mean()), first_four=float(diff[:4][mask[:4]].mean())))
        for row in labels:
            window = row['window']; current = ds.at(window)['current']
            seed = 189000 + 10000 * window['episode_index'] + window['frame']
            with intent.spatial.capture(reader) as seen:
                runtime.predict_action(current, seed)
            assert seen['mask'] == [True] * 4
            log_probability = intent.spatial.wrist_log_distribution(seen['q'][0], seen['k'][0], reader.heads)
            selected = intent.support(row); active = int(row['second_moves'])
            masses = log_probability.exp().cpu().numpy()[selected].sum(axis=-1)
            correct = 1. if masses[active] > masses[1 - active] else .5 if masses[active] == masses[1 - active] else 0.
            episodes[window['episode_index']].append(correct)
            motion.append(dict(window=window, moving_mass=float(masses[active]), static_mass=float(masses[1-active]),
                               moving_above_static=correct, nll=float(intent.loss(log_probability, selected, active))))
    return dict(action=actions, motion=motion, action_mae=mean(r['mae'] for r in actions),
                first_four=mean(r['first_four'] for r in actions),
                attention_episode_macro=mean(mean(a) for a in episodes.values()), attention_nll=mean(r['nll'] for r in motion))


def train():
    import gc
    import torch

    from v34.verify_training import same_values
    from v92_checkpoint_io.checkpoint import load, save
    from v98_native_relation_qualification.qualify import state
    from v104_action_key_runtime.runtime import Runtime as Archived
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
    control = Archived(out / 'matched_runtime', 'none', inference=True)
    assert load(p['control']['receipt'], control, control_plan())['step'] == LAST
    assert native.fingerprint(control.model) == p['control']['parameter_sha256']
    ref = out / 'validation_matched_native_10000.json'
    write(ref, validate(control, p, labels))
    del control
    gc.collect()
    torch.cuda.empty_cache()
    actor = native.restore(out / 'runtime', native.native_plan())
    base, pinned = native.pinned_model('none')
    optimizer = native.optimizer(actor)
    assert pinned['sha256'] == p['base_sha'] and load(pinned['receipt'], actor, base, optimizer)['step'] == START
    assert actor.teacher is None
    ds = native.Windows('train')
    gradient = None
    trace = out / 'updates.jsonl'
    with patch.object(previous.qualify, 'objective', objective), trace.open('x', buffering=1) as f:
        for spec in p['matched_schedule']:
            line = previous.update(actor, optimizer, ds, spec, p['calibration'], gradient is None)
            gradient = gradient or line['gradient']
            f.write(json.dumps(line) + '\n')
            if line['step'] % 100 == 0:
                print('MOTION_CHOICE_ACTUAL_UPDATES', line['step'], flush=True)
            if line['step'] in (7500, LAST):
                write(out / f"validation_{line['step']}.json", validate(actor, p, labels))
    coverage = ds.coverage_report()
    assert coverage['split'] == 'train' and coverage['unique_episodes'] == 308 and gradient
    with storage_snapshot_lock():
        room = capacity(p['capacity_forecast'])
        write(out / 'capacity_at_save.json', room)
        assert room['admitted']
        saved = save(ASSETS / 'training' / 'checkpoint_10000.pt.gz', actor, optimizer, LAST, coverage, p)
        assert saved['bytes'] <= TRAIN_BYTES
    example = native.Windows('validation').get(0)['current']
    before = state(actor, optimizer)
    actions = actor.predict_action(example, 19)
    with torch.no_grad():
        next(x for x in actor.model.parameters() if x.requires_grad).add_(.01)
        next(iter(optimizer.state.values()))['exp_avg'].add_(.02)
        torch.rand(3, device='cuda')
    assert load(saved, actor, p, optimizer)['step'] == LAST and same_values(state(actor, optimizer), before)
    assert np.array_equal(actions, actor.predict_action(example, 19)) and len(actor.model.action_model.routing_trace) == 32
    final = out / f'validation_{LAST}.json'
    a, b = read(ref), read(final)
    assert [r['key'] for r in a['action']] == [r['key'] for r in b['action']]
    assert [r['window'] for r in a['motion']] == [r['window'] for r in b['motion']]
    comparison = out / 'comparison_clean.json'
    write(comparison, dict(control_sha256=sha(ref), candidates_sha256=sha(final),
                           metrics={m: [a[m], b[m]] for m in ('action_mae', 'first_four', 'attention_episode_macro', 'attention_nll')}))
    point = dict(step=LAST, receipt=saved, full_restore_exact=True, fingerprint=native.fingerprint(actor.model),
                 validation=str(final), validation_sha256=sha(final))
    write(out / 'completed.json', dict(utc=now(), job=job, node=device['NodeList'], plan=p['identity_sha256'],
          new_updates=LAST-START, coverage=coverage, gradient=gradient, updates_sha256=sha(trace), point=point,
          matched_validation=str(ref), comparison=str(comparison), comparison_sha256=sha(comparison),
          no_teacher_in_policy=True, original_clean_only=True, new_rollouts=0))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--train', action='store_true')
    train() if cli.parse_args().train else admit()
