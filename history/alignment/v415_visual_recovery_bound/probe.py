"""Restore camera pixels at fixed points of archived background-failure trajectories."""

from argparse import ArgumentParser
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
ARCHIVE = BASE.parent / 'v243_target_approach/plan.json'
SPATIAL = BASE.parent / 'v411_wrist_scene_partition/verified.json'
PRIOR = BASE.parent / 'v410_gripper_phase_atlas/development/open_phase_wrist_atlas/plan.json'
SCENE_PROOF = BASE.parent / 'reports/native784_coverage_after_camera_and_noise_20261122.json'
VENDOR = ROOT / 'alignment/vendor/LIBERO-plus'
ASSETS = VENDOR / 'libero/libero'
CONDITIONS = (('wrist_64', 64, False), ('both_64', 64, True), ('both_192', 192, True))
BASE_SEED, HORIZON, BLOCK = 7, 520, 8
SHARDS = 4
PILOT_CASES = 2


def read(path):
    return json.loads(Path(path).read_text())


def array_hash(value):
    from hashlib import sha256

    return sha256(np.asarray(value).tobytes()).hexdigest()


def command_block(plan):
    assert plan.shape == (BLOCK, 7) and np.isfinite(plan).all()
    result = plan.copy()
    result[:, 6] = np.where(result[:, 6] < .5, 1., -1.)
    return result


def fixture():
    planned = np.zeros((BLOCK, 7), dtype=np.float32)
    planned[:, 6] = [0, .2, .49, .5, .7, 1, 0, 1]
    sent = command_block(planned)
    np.testing.assert_array_equal(sent[:, :6], planned[:, :6])
    np.testing.assert_array_equal(sent[:, 6], [1, 1, 1, -1, -1, -1, 1, -1])
    assert all(cut % BLOCK == 0 and HORIZON > cut for _, cut, _ in CONDITIONS)


def freeze():
    fixture()
    archive, previous, spatial = map(read, (ARCHIVE, PRIOR, SPATIAL))
    assert len(spatial['rows']) == 80
    selected = {key: row for key, row in sorted(archive['cases'].items()) if row['persistent_background_failure']}
    hard = set(read(SCENE_PROOF)['remaining_cases'])
    assert len(selected) == 24 and set(selected) == {key for key in hard if '_c1_' in key}
    assert previous['point']['step'] == 10000
    assert archive['identity_sha256'] == digest({k: v for k, v in archive.items() if k != 'identity_sha256'})
    checkpoint = previous['point']
    paths = [Path(__file__), ARCHIVE, PRIOR, SPATIAL, SCENE_PROOF, *BASE.glob('*.sbatch')]
    for key, record in selected.items():
        case, spec = record['case'], record['case']['spec']
        assert case['category'] == 'Background Textures' and spec['policy_seed'] == BASE_SEED
        meta = read(record['metadata'])
        assert record['steps'] == HORIZON and record['success'] is False and record['termination'] == '520_step_limit'
        assert meta['checkpoint_sha256'] == checkpoint['receipt']['sha256'] and meta['protocol_sha256'] == previous['protocol']
        assert sha(record['actions']) == record['actions_sha256'] and sha(record['metadata']) == record['metadata_sha256']
        assert sha(case['canonical_start_reference']) == case['canonical_reference_sha256']
        plus_bddl = ASSETS / 'bddl_files/libero_10' / f"{spec['name']}.bddl"
        clean_bddl = ASSETS / 'bddl_files/libero_10' / f"{spec['base_task_name']}.bddl"
        init = ASSETS / 'init_files/libero_10' / f"{spec['base_task_name']}.pruned_init"
        paths.extend((Path(record['actions']), Path(record['metadata']), Path(record['initial']),
                      Path(case['canonical_start_reference']), plus_bddl, clean_bddl, init))
        record.update(plus_bddl=str(plus_bddl), clean_bddl=str(clean_bddl), plus_init=str(init))
        assert key == case['case_id']
    shards = {str(i): list(selected)[i::SHARDS] for i in range(SHARDS)}
    plan = dict(utc=now(), source_checkpoint=checkpoint, protocol=previous['protocol'], cases=selected,
                shards=shards, conditions=CONDITIONS, privileged_diagnostic=True, new_updates=0,
                new_scored_evaluation_trials=0, plus_training_inputs=0, formal_cases=0,
                sources={str(path): sha(path) for path in sorted(set(paths))})
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)
    print('VISUAL_RECOVERY_BOUND_LOCKED', plan['identity_sha256'], len(selected), flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert p['privileged_diagnostic'] and p['new_updates'] == p['new_scored_evaluation_trials'] == p['formal_cases'] == 0
    assert all(sha(path) == value for path, value in p['sources'].items())
    return p


def assigned_cases(p, shard, pilot):
    keys = p['shards'][str(shard)]
    if shard == 0:
        return keys[:PILOT_CASES] if pilot else keys[PILOT_CASES:]
    assert not pilot
    return keys


def physics(env):
    return env.sim.get_state().flatten()


def same_physics(a, b):
    np.testing.assert_allclose(physics(a), physics(b), rtol=0, atol=1e-10)


def observe(raw, instruction):
    from robosuite.utils.transform_utils import quat2axisangle
    from wrappers.models import CurrentObservation
    from v395_causal_sensor_history.probe import images

    proprio = np.r_[raw['robot0_eef_pos'], quat2axisangle(raw['robot0_eef_quat']),
                    raw['robot0_gripper_qpos']].astype(np.float32)
    return CurrentObservation(*images(raw), proprio, instruction)


def use_context(env):
    context = env.sim._render_context_offscreen
    if context is not None:
        context.gl_ctx.make_current()


def initialize(env, state):
    import torch

    use_context(env)
    np.random.seed(BASE_SEED)
    torch.manual_seed(BASE_SEED)
    torch.cuda.manual_seed_all(BASE_SEED)
    env.seed(BASE_SEED)
    env.reset()
    env.set_init_state(state)
    for _ in range(10):
        latest, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        assert not done
    return latest


def step_pair(plus, clean, action):
    use_context(plus)
    noise, _, done, _ = plus.step(action.tolist())
    use_context(clean)
    pristine, _, clean_done, _ = clean.step(action.tolist())
    goal = bool(plus.check_success())
    assert goal == bool(clean.check_success()) and bool(done) == bool(clean_done)
    same_physics(plus, clean)
    return noise, pristine, bool(done), goal


def predict(runtime, current, seed):
    seen = []
    prepare = runtime.prepare_current

    def track(observation, requested, *args, **kwargs):
        assert observation is current and requested == seed
        data = prepare(observation, requested, *args, **kwargs)
        seen.append(data['seed'])
        return data

    with patch.object(runtime, 'prepare_current', track):
        block = runtime.predict_action(current, seed)
    assert seen == [seed]
    return command_block(block)


def one(runtime, env_class, record, archived, initial, condition):
    from wrappers.models import CurrentObservation

    name, branch, both = condition
    case = record['case']
    reference = read(case['canonical_start_reference'])
    instruction = reference['instruction']
    with ExitStack() as stack:
        def create(bddl):
            env = env_class(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
            stack.callback(env.close)
            obs = initialize(env, initial)
            return env, obs

        plus, raw = create(record['plus_bddl'])
        clean, pristine = create(record['clean_bddl'])
        current = observe(raw, instruction)
        start = dict(image_sha256=array_hash(current.image), wrist_sha256=array_hash(current.wrist_image),
                     proprio_sha256=array_hash(current.proprio), instruction=instruction,
                     post_warmup_simulator_state_sha256=array_hash(physics(plus)))
        assert start == reference, ('Exact original Plus start', case['case_id'], start, reference)
        same_physics(plus, clean)
        np.testing.assert_array_equal(physics(plus), np.load(record['initial'], allow_pickle=False))
        for action in archived[:branch]:
            raw, pristine, done, success = step_pair(plus, clean, action)
            assert not done and not success

        current = observe(raw, instruction)
        twin = observe(pristine, instruction)
        np.testing.assert_array_equal(current.proprio, twin.proprio)
        state_sha256 = array_hash(physics(plus))
        command_seed = BASE_SEED + branch // BLOCK
        control = predict(runtime, current, command_seed)
        np.testing.assert_array_equal(control, archived[branch:branch + BLOCK], err_msg=case['case_id'])
        first_rgb = {view: [array_hash(getattr(o, view)) for o in (current, twin)] for view in ('image', 'wrist_image')}

        seeds, executed = [], []
        for index in range(branch, HORIZON):
            if index % BLOCK == 0:
                twin = observe(pristine, instruction)
                current = observe(raw, instruction)
                np.testing.assert_array_equal(current.proprio, twin.proprio)
                visual = CurrentObservation(twin.image if both else current.image, twin.wrist_image,
                                            current.proprio, instruction)
                seed = BASE_SEED + index // BLOCK
                candidate = predict(runtime, visual, seed)
                seeds.append(seed)
            action = candidate[index % BLOCK]
            executed.append(action)
            raw, pristine, done, success = step_pair(plus, clean, action)
            if done or success:
                break
        return dict(case=case['case_id'], condition=name, branch_step=branch,
                    success=success, final_step=index + 1, simulator_done=done, first_seed=command_seed,
                    seeds=seeds, past_actions_sha256=array_hash(archived[:branch]),
                    archived_first_block_sha256=array_hash(control), branch_physics_sha256=state_sha256,
                    checked_steps=index + 1, raw_and_reference_rgb=first_rgb), np.asarray(executed)


def run(shard, pilot=False):
    import torch
    from bind_egl_cuda import bind_egl_to_current_cuda
    from simulator_logging import prepare_simulator_logging
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    keys = assigned_cases(p, shard, pilot)
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / 'alignment/configs/libero_plus')
    sys.path.insert(0, str(VENDOR))
    bind_egl_to_current_cuda(out / 'binding')
    from libero.libero.envs import OffScreenRenderEnv, env_wrapper

    assert Path(env_wrapper.__file__).is_relative_to(VENDOR)
    checkpoint = p['source_checkpoint']
    source = gallery.checked()
    assert source['source_checkpoint'] == checkpoint
    runtime = native.restored(out, {'checkpoint': checkpoint['receipt']['sha256']}, checkpoint, source)
    state = FrozenCheckpointFingerprint()
    assert state(runtime.model) == checkpoint['fingerprint']
    runtime.model.requires_grad_(False)
    rows = []
    with torch.no_grad():
        for key in keys:
            record = p['cases'][key]
            spec = record['case']['spec']
            raw = torch.load(record['plus_init'], map_location='cpu', weights_only=False)[spec['init_state_id']]
            assert array_hash(np.asarray(raw, dtype=np.float64)) == record['raw']
            archived = np.load(record['actions'], allow_pickle=False)
            for condition in CONDITIONS:
                result, actions = one(runtime, OffScreenRenderEnv, record, archived, raw, condition)
                saved = out / f"{key}_{condition[0]}.npy"
                np.save(saved, actions, allow_pickle=False)
                result.update(actions=str(saved), actions_sha256=sha(saved))
                rows.append(result)
                write(out / 'progress.json', dict(plan=p['identity_sha256'], rows=rows))
                print('VISUAL_RECOVERY_CONTINUATION', key, condition[0], result['success'], result['final_step'], flush=True)
    assert state(runtime.model) == checkpoint['fingerprint']
    write(out / 'completed.json', dict(plan=p['identity_sha256'], shard=shard, pilot=pilot, rows=rows,
                                      no_new_model_updates=True, release_checkpoint=checkpoint['receipt']['sha256']))


def audit(jobs, pilot=False):
    from v166_clean_object_motion_readout.probe import slurm_done

    p = checked()
    assert len(jobs) == (1 if pilot else SHARDS + 1)
    schedule = [(0, jobs[0], True)]
    if not pilot:
        schedule.extend((shard, job, False) for shard, job in enumerate(jobs[1:]))
    rows, sources = [], {}
    for shard, job, is_pilot in schedule:
        slurm_done(job)
        source = BASE / f'GPU_{job}/completed.json'
        result = read(source)
        assert result['plan'] == p['identity_sha256'] and result['shard'] == shard and result['pilot'] == is_pilot
        assert result['no_new_model_updates'] and result['release_checkpoint'] == p['source_checkpoint']['receipt']['sha256']
        keys = assigned_cases(p, shard, is_pilot)
        assert [(r['case'], r['condition']) for r in result['rows']] == [(k, a) for k in keys for a, _, _ in CONDITIONS]
        sources[str(source)] = sha(source)
        for key in keys:
            twin = [r for r in result['rows'] if r['case'] == key]
            assert twin[0]['branch_physics_sha256'] == twin[1]['branch_physics_sha256']
        for row in result['rows']:
            record = p['cases'][row['case']]
            replayed = np.load(record['actions'], allow_pickle=False)
            part = np.load(row['actions'], allow_pickle=False)
            branch = row['branch_step']
            assert row['archived_first_block_sha256'] == array_hash(replayed[branch:branch + BLOCK])
            assert row['past_actions_sha256'] == array_hash(replayed[:branch])
            assert row['seeds'] == [BASE_SEED + i // BLOCK for i in range(branch, row['final_step'], BLOCK)]
            assert row['actions_sha256'] == sha(row['actions']) and row['checked_steps'] == row['final_step']
            assert part.shape == (row['final_step'] - branch, 7) and np.isfinite(part).all()
        rows.extend(result['rows'])
    summary = {name: dict(success=sum(r['success'] for r in rows if r['condition'] == name),
                          complete=sum(r['condition'] == name for r in rows)) for name, _, _ in CONDITIONS}
    target = BASE / ('verified_pilot.json' if pilot else 'verified.json')
    write(target, dict(plan=p['identity_sha256'], pilot=pilot, privileged_diagnostic=True,
                       actual_continuations=len(rows), rows=rows, results=summary, sources=sources,
                       new_scored_evaluation_trials=0, new_optimizer_updates=0))
    print('VISUAL_RECOVERY_RESOLVED', summary, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    sub.add_parser('fixture')
    sub.add_parser('freeze')
    run_parser = sub.add_parser('run')
    run_parser.add_argument('shard', type=int, choices=range(SHARDS))
    run_parser.add_argument('--pilot', action='store_true')
    check_parser = sub.add_parser('audit')
    check_parser.add_argument('jobs', nargs='+')
    check_parser.add_argument('--pilot', action='store_true')
    args = vars(parser.parse_args())
    {'freeze': freeze, 'fixture': fixture, 'run': run, 'audit': audit}[args.pop('stage')](**args)
