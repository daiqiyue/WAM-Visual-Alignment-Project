"""Repeat the clean v184 continuation with fixed alternative training orders."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from v33.common import allocation, digest, now, sha, write
from v34.verify_training import same_values
from v84_head_fit.checkpoint import named_trainables
from v92_checkpoint_io.checkpoint import load, save
from v98_native_relation_qualification.qualify import state
from v184_query_free_wrist_policy import production as original
from .fresh_panel_plan import HERE


INPUTS = HERE / 'replication_input_preflight.json'
PLAN = HERE / 'replica_training_lock.json'
OUTPUT = HERE / 'replica_training'
SEEDS = (1, 2)
START, END = original.START, original.LAST


def schedule(parent, variant):
    base = parent['matched_schedule']
    blocks = variant['four_step_block_permutation']
    assert len(base) == END - START and len(base) == 4 * len(blocks)
    assert sorted(blocks) == list(range(len(blocks)))
    order = [4 * block + offset for block in blocks for offset in range(4)]
    result = [dict(base[slot], index=START + index) for index, slot in enumerate(order)]
    assert all(row['window']['split'] == 'train' for row in result)
    assert all(bool(row['label']) == (index % 4 == 3) for index, row in enumerate(result))
    assert all(row['label']['window']['split'] == 'train' for row in result if row['label'])
    assert sum(index != slot for index, slot in enumerate(order)) == variant['positions_changed']
    episodes = {row['window']['episode_index'] for row in result}
    assert len(episodes) == 308 and sum(bool(row['label']) for row in result) == 1250
    return result


def check_inputs():
    inputs = original.read(INPUTS)
    assert inputs['new_updates'] == inputs['new_policy_rollouts'] == 0
    assert all(sha(source) == h for source, h in inputs['sources'].items())
    parent = original.checked()
    receipt = inputs['parent_checkpoint']
    assert parent['base_sha'] == receipt['sha256'] == sha(receipt['path'])
    assert receipt['exact_training_resume_available']
    return inputs, parent


def freeze():
    assert not PLAN.exists()
    inputs, parent = check_inputs()
    paths = (Path(__file__), INPUTS, Path(original.__file__), Path(original.native.__file__),
             Path(original.native.actor.__code__.co_filename), HERE / 'REPLICA_TRAINING.sbatch')
    plan = dict(frozen_at=now(), sources={str(p): sha(p) for p in paths}, source_plan=parent['identity_sha256'],
                original_clean_only=True, schedule={str(seed): digest(schedule(parent, inputs['replicas'][str(seed)]))
                                                    for seed in SEEDS},
                policy_candidates=2, pretrained_and_first_5000_updates_shared=True,
                validation_windows=len(parent['validation']), retained_updates_per_candidate=END - START,
                intermediate_step=7500, endpoint=END, checkpoint_selection='fixed final step',
                scoring=False)
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)
    print('Locked clean replicated orders', plan['identity_sha256'], flush=True)


def checked(seed):
    inputs, parent = check_inputs()
    plan = original.read(PLAN)
    assert plan['identity_sha256'] == digest({key: value for key, value in plan.items() if key != 'identity_sha256'})
    assert all(sha(source) == h for source, h in plan['sources'].items())
    assert plan['source_plan'] == parent['identity_sha256'] and plan['original_clean_only'] and not plan['scoring']
    rows = schedule(parent, inputs['replicas'][str(seed)])
    assert digest(rows) == plan['schedule'][str(seed)]
    return inputs, parent, plan, rows


def checkpoint(out, runtime, optimizer, step, coverage, plan):
    path = out / f'checkpoint_{step:05}.pt.gz'
    receipt = save(path, runtime, optimizer, step, coverage, plan)
    assert receipt['bytes'] < 100_000_000 and receipt['exact_training_resume_available']
    current = state(runtime, optimizer)
    with torch.no_grad():
        next(iter(named_trainables(runtime).values())).add_(.01)
        next(iter(optimizer.state.values()))['exp_avg'].add_(.02)
        torch.rand(3, device='cuda')
    loaded = load(receipt, runtime, plan, optimizer)
    assert loaded['step'] == step and same_values(current, state(runtime, optimizer))
    return dict(step=step, receipt=receipt, exact_parameter_optimizer_rng_roundtrip=True,
                checkpoint_fingerprint=original.native.fingerprint(runtime.model), coverage=coverage)


def full_coverage(seen):
    counts = Counter(row['window']['episode_index'] for row in seen)
    unique = {(row['window']['episode_index'], row['window']['frame']) for row in seen}
    return dict(split='train', retained_updates=len(seen), unique_episodes=len(counts), distinct_windows=len(unique),
                supervised_updates=sum(bool(row['label']) for row in seen), episodes=dict(sorted(counts.items())))


def run(seed):
    inputs, parent, plan, rows = checked(seed)
    native = original.native
    native.assert_training_allowed()
    place = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    seed_dir = OUTPUT / f'order_{seed}'
    seed_dir.mkdir(parents=True, exist_ok=True)
    with (seed_dir / 'active.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not list(seed_dir.glob('*/completed.json'))
        out = seed_dir / place['JobId']
        out.mkdir()
        write(out / 'allocation.json', dict(allocation=place, plan=plan['identity_sha256'], seed=seed))

        qualification = original.read(parent['clean_pairs'])
        labels = qualification['rows']['validation']
        fitted = original.fitted_readout(parent['supervisor'], sorted({r['window']['task_index'] for r in labels}))
        source = original.qualify.source
        projection = torch.randn((2048, source.FEATURE_WIDTH), generator=torch.Generator().manual_seed(source.PROJECTION_SEED)).cuda()
        projection /= source.FEATURE_WIDTH ** .5
        runtime = native.restore(out / 'runtime', native.native_plan())
        optimizer = native.optimizer(runtime)
        prior_plan, original_parent = native.pinned_model('none')
        assert original_parent['receipt'] == inputs['parent_checkpoint'] and runtime.teacher is None
        assert load(original_parent['receipt'], runtime, prior_plan, optimizer)['step'] == START

        values = native.Windows('train')
        begin = resume(seed_dir, out, runtime, optimizer, rows, plan)
        seen = rows[:begin - START]
        journal = out / 'updates.jsonl'
        first_probe = None
        with patch.multiple(native, auxiliary=original.auxiliary, assert_current=original.qualify.direct_wrist), \
                journal.open('x', buffering=1) as trace:
            for row in rows[begin - START:]:
                step = row['index'] + 1
                entry = native.update(runtime, optimizer, values, row, parent['calibration'], None,
                                      projection, fitted, check=step == START + 4)
                assert entry['step'] == step and entry['key'] == row['reference']['key']
                if step == START + 4:
                    assert entry['gradient']['video_lora_gradient'] > 0
                trace.write(json.dumps(entry, allow_nan=False) + '\n')
                seen.append(row)
                if step == START + 16:
                    first_probe = verify_next_update(out, runtime, optimizer, values, rows[16], parent,
                                                     projection, fitted, full_coverage(seen), plan)
                if step % 250 == 0:
                    print('replica', seed, 'update', step, flush=True)
                if step in (7500, END):
                    validate_and_save(out, runtime, optimizer, step, seen, parent, labels, projection, fitted, plan)

        coverage = full_coverage(seen)
        assert (coverage['retained_updates'], coverage['unique_episodes'], coverage['supervised_updates']) == (5000, 308, 1250)
        write(out / 'completed.json', dict(utc=now(), node=place['NodeList'], job=place['JobId'], seed=seed,
              plan=plan['identity_sha256'], clean_only=True, point=original.read(out / f'checkpoint_{END:05}.json'),
              coverage=coverage, update_log=sha(journal), new_rollouts=0, qualification_this_job=first_probe))


def verify_next_update(out, runtime, optimizer, data, following, parent, projection, fitted, coverage, plan):
    point = checkpoint(out, runtime, optimizer, START + 16, coverage, plan)
    theta = point['receipt']
    arguments = (runtime, optimizer, data, following, parent['calibration'], None, projection, fitted)
    a = original.native.update(*arguments, check=False)
    result = state(runtime, optimizer)
    assert load(theta, runtime, plan, optimizer)['step'] == START + 16
    b = original.native.update(*arguments, check=False)
    assert a == b and same_values(result, state(runtime, optimizer))
    assert load(theta, runtime, plan, optimizer)['step'] == START + 16
    evidence = dict(checkpoint=theta, retained_updates=16, next_update_replayed_exactly=True, diagnostic_updates=2,
                    next_step=following['index'] + 1, next_loss=a)
    write(out / 'qualification.json', evidence)
    print('exact replica save/restore and next update passed', flush=True)
    return evidence


def resume(seed_dir, out, runtime, optimizer, schedule_rows, plan):
    candidate_files = list(seed_dir.glob('*/checkpoint_07500.json'))
    if not candidate_files:
        return START
    file, = candidate_files
    last = original.read(file)
    assert last['coverage'] == full_coverage(schedule_rows[:2500])
    assert last['exact_parameter_optimizer_rng_roundtrip']
    assert last['validation_sha256'] == sha(last['validation'])
    old_trace = file.with_name('updates.jsonl')
    with old_trace.open() as stream:
        for row in schedule_rows[:2500]:
            ran = json.loads(next(stream))
            assert ran['step'] == row['index'] + 1 and ran['key'] == row['reference']['key']
    assert load(last['receipt'], runtime, plan, optimizer)['step'] == 7500
    assert original.native.fingerprint(runtime.model) == last['checkpoint_fingerprint']
    write(out / 'resume.json', dict(checkpoint=str(file), checkpoint_sha256=sha(file), resumed_after_step=7500,
                                   verified_prior_update_prefix=str(old_trace)))
    return 7500


def validate_and_save(out, runtime, optimizer, step, seen, parent, labels, projection, fitted, plan):
    validation = out / f'validation_{step}.json'
    write(validation, original.validate(runtime, parent, labels, projection, fitted))
    coverage = full_coverage(seen)
    record = checkpoint(out, runtime, optimizer, step, coverage, plan)
    sample = original.native.Windows('validation').get(0)['current']
    action = runtime.predict_action(sample, 19)
    assert load(record['receipt'], runtime, plan, optimizer)['step'] == step
    assert np.array_equal(action, runtime.predict_action(sample, 19))
    assert len(runtime.model.action_model.routing_trace) == 32
    write(out / f'checkpoint_{step:05}.json', dict(record, validation=str(validation),
          validation_sha256=sha(validation), physical_action_roundtrip=True))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'check', 'run'))
    parser.add_argument('seed', type=int, choices=SEEDS, nargs='?')
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze()
    else:
        assert args.seed is not None
        if args.command == 'check':
            _, _, _, schedule_rows = checked(args.seed)
            print(full_coverage(schedule_rows), flush=True)
        else:
            run(args.seed)
