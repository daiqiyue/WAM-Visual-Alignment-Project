"""Measure which commanded degrees of freedom account for visual recovery."""

from argparse import ArgumentParser
from contextlib import ExitStack
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v415_visual_recovery_bound import probe as replay


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
PARENT = replay.PLAN
PARENT_CHECK = replay.checked
REFERENCE = replay.BASE / 'verified.json'
BRANCH = 64
CONDITIONS = (('clean_translation', BRANCH, slice(0, 3)), ('clean_rotation_gripper', BRANCH, slice(3, 7)))
read = replay.read


def mix(original, clean, columns):
    assert original.shape == clean.shape == (replay.BLOCK, 7) and original.dtype == clean.dtype
    commands = original.copy()
    commands[:, columns] = clean[:, columns]
    return commands


def fixture():
    a = np.arange(56, dtype=np.float64).reshape(8, 7)
    b = a + .125
    first = mix(a, b, CONDITIONS[0][2])
    second = mix(a, b, CONDITIONS[1][2])
    for start, stop, selected, rejected in ((0, 3, first, second), (3, 7, second, first)):
        np.testing.assert_array_equal(selected[:, start:stop], b[:, start:stop])
        np.testing.assert_array_equal(rejected[:, start:stop], a[:, start:stop])
    np.testing.assert_array_equal(mix(a, a, slice(0, 3)), a)


def freeze():
    fixture()
    parent = PARENT_CHECK()
    previous = read(REFERENCE)
    assert previous['plan'] == parent['identity_sha256'] and previous['actual_continuations'] == 72
    assert previous['new_optimizer_updates'] == previous['new_scored_evaluation_trials'] == 0
    rows = [row for row in previous['rows'] if row['condition'] == 'both_64']
    assert len(rows) == 24 and sum(row['success'] for row in rows) == 19
    assert {r['case'] for r in rows} == parent['cases'].keys()
    paths = [Path(__file__), Path(replay.__file__), PARENT, REFERENCE, *BASE.glob('*.sbatch')]
    paths.extend(Path(r['actions']) for r in rows)
    plan = {k: parent[k] for k in ('source_checkpoint', 'cases', 'shards')}
    plan.update(utc=now(), replay_plan=parent['identity_sha256'], switch=BRANCH, conditions=[c[0] for c in CONDITIONS],
                sources={str(p): sha(p) for p in paths}, new_policy_updates=0, training_uses_plus=False, formal_trials=0,
                purpose='privileged paired causal diagnostic; no direct benchmark scores')
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)
    print('COMMAND_COMPONENTS_LOCKED', plan['identity_sha256'], flush=True)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(p) == h for p, h in plan['sources'].items())
    return plan


def history():
    return {r['case']: r for r in read(REFERENCE)['rows'] if r['condition'] == 'both_64'}


def branch(runtime, env_class, record, original, initial, condition, prior):
    name, start_step, columns = condition
    case = record['case']['case_id']
    reference = read(record['case']['canonical_start_reference'])
    instruction = reference['instruction']
    with ExitStack() as stack:
        def create(bddl):
            env = env_class(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
            stack.callback(env.close)
            return env, replay.initialize(env, initial)

        plus, raw = create(record['plus_bddl'])
        clean, pixels = create(record['clean_bddl'])
        obs = replay.observe(raw, instruction)
        state = replay.physics(plus)
        h = replay.array_hash
        assert reference == dict(image_sha256=h(obs.image), wrist_sha256=h(obs.wrist_image), proprio_sha256=h(obs.proprio),
                                 instruction=instruction, post_warmup_simulator_state_sha256=h(state))
        np.testing.assert_array_equal(state, np.load(record['initial'], allow_pickle=False))
        replay.same_physics(plus, clean)
        for action in original[:start_step]:
            raw, pixels, done, success = replay.step_pair(plus, clean, action)
            assert not done and not success
        state_hash = h(replay.physics(plus))
        assert state_hash == prior['branch_physics_sha256']
        seeds, native_blocks, clean_blocks, output = [], [], [], []
        for step in range(start_step, replay.HORIZON):
            if step % replay.BLOCK == 0:
                plus_obs, clean_obs = (replay.observe(val, instruction) for val in (raw, pixels))
                np.testing.assert_array_equal(plus_obs.proprio, clean_obs.proprio)
                seed = replay.BASE_SEED + step // replay.BLOCK
                native = replay.predict(runtime, plus_obs, seed)
                recovered = replay.predict(runtime, clean_obs, seed)
                if step == start_step:
                    rgb = {view: [h(getattr(o, view)) for o in (plus_obs, clean_obs)] for view in ('image', 'wrist_image')}
                    assert rgb == prior['raw_and_reference_rgb']
                    np.testing.assert_array_equal(native, original[step:step + replay.BLOCK])
                    np.testing.assert_array_equal(recovered, np.load(prior['actions'], allow_pickle=False)[:replay.BLOCK])
                seeds.append(seed)
                native_blocks.append(native)
                clean_blocks.append(recovered)
                mixed = mix(native, recovered, columns)
            action = mixed[step % replay.BLOCK]
            output.append(action)
            raw, pixels, done, success = replay.step_pair(plus, clean, action)
            if done or success:
                break
    folder = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    witness = folder / f'{case}_{name}_sources.npz'
    np.savez_compressed(witness, native=np.stack(native_blocks), clean=np.stack(clean_blocks))
    return dict(case=case, condition=name, branch_step=start_step, success=success, final_step=step + 1,
                sim_done=done, branch_physics=state_hash, seeds=seeds, prefix_hash=h(original[:start_step]),
                starting_rgb=rgb, witness=str(witness), witness_sha256=sha(witness), privileged=True), np.stack(output)


def run(shard):
    parents = history()

    def treatment(runtime, env, record, archived, initial, condition):
        return branch(runtime, env, record, archived, initial, condition, parents[record['case']['case_id']])

    # The audited parent owns bootstrap, deterministic inference and weight fingerprint checks.
    with patch.multiple(replay, BASE=BASE, checked=checked, CONDITIONS=CONDITIONS, one=treatment,
                        assigned_cases=lambda plan, index, pilot: plan['shards'][str(index)]):
        replay.run(shard)


def audit(jobs):
    plan, parents = checked(), history()
    assert len(jobs) == len(plan['shards'])
    cells, sources = {}, {}
    for shard, job in enumerate(jobs):
        slurm_done(job)
        receipt = BASE / f'GPU_{job}/completed.json'
        result = read(receipt)
        sources[str(receipt)] = sha(receipt)
        assert result['plan'] == plan['identity_sha256'] and result['shard'] == shard and not result['pilot']
        assert result['no_new_model_updates'] and result['release_checkpoint'] == plan['source_checkpoint']['receipt']['sha256']
        expected = [(case, name) for case in plan['shards'][str(shard)] for name, _, _ in CONDITIONS]
        assert [(r['case'], r['condition']) for r in result['rows']] == expected
        for row in result['rows']:
            case, name = row['case'], row['condition']
            prior = parents[case]
            record = plan['cases'][case]
            assert row['privileged'] and row['branch_step'] == BRANCH
            assert row['branch_physics'] == prior['branch_physics_sha256'] and row['starting_rgb'] == prior['raw_and_reference_rgb']
            assert row['prefix_hash'] == prior['past_actions_sha256']
            assert row['seeds'] == [replay.BASE_SEED + step // replay.BLOCK for step in range(BRANCH, row['final_step'], replay.BLOCK)]
            assert sha(row['actions']) == row['actions_sha256'] and sha(row['witness']) == row['witness_sha256']
            actions = np.load(row['actions'], allow_pickle=False)
            with np.load(row['witness'], allow_pickle=False) as witness:
                native, clean = witness['native'], witness['clean']
            assert native.shape == clean.shape == (len(row['seeds']), replay.BLOCK, 7)
            np.testing.assert_array_equal(native[0], np.load(record['actions'], allow_pickle=False)[BRANCH:BRANCH + replay.BLOCK])
            np.testing.assert_array_equal(clean[0], np.load(prior['actions'], allow_pickle=False)[:replay.BLOCK])
            columns = next(columns for arm, _, columns in CONDITIONS if arm == name)
            recombined = np.concatenate([mix(a, b, columns) for a, b in zip(native, clean, strict=True)])
            assert actions.shape == (row['final_step'] - BRANCH, 7) and np.isfinite(actions).all()
            np.testing.assert_array_equal(actions, recombined[:len(actions)])
            cells.setdefault(case, {})[name] = row
    assert len(cells) == 24 and sum(map(len, cells.values())) == 48
    counts = {name: sum(group[name]['success'] for group in cells.values()) for name, _, _ in CONDITIONS}
    pairs = {case: {'native': False, 'full_visual': parents[case]['success'],
                    **{name: data['success'] for name, data in group.items()}} for case, group in cells.items()}
    write(BASE / 'verified.json', dict(utc=now(), privileged=True, actual_continuations=48, counts=counts, pairs=pairs, rows=cells,
                                       plan=plan['identity_sha256'], sources=sources, optimizer_updates=0, scored_rollouts=0))
    print('COMMAND_COMPONENTS_VERIFIED', counts, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    stages.add_parser('fixture')
    stages.add_parser('freeze')
    stages.add_parser('run').add_argument('shard', type=int, choices=range(replay.SHARDS))
    stages.add_parser('audit').add_argument('jobs', nargs='+')
    args = vars(parser.parse_args())
    {'fixture': fixture, 'freeze': freeze, 'run': run, 'audit': audit}[args.pop('stage')](**args)
