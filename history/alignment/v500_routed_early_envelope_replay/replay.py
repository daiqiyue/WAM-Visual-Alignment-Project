"""Measure the frozen reach alarm on already executed v398 and v184 trajectories."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v33.evaluate import array_hash
from v291_refresh_failure_physics.replay import VENDOR, artifact
from v487_grasp_transition_refresh import evaluate as reference
from v497_early_envelope_policy_switch.gate import Gate, fixture


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
ROUTER = BASE.parent / 'v398_texture_rank_routing'
PREFIX = ROUTER / 'verified_actual_prefix_140.json'
SCREEN = BASE.parent / 'v496_early_approach_envelope/verified.json'
LAST_STEP = 128
STRIDE = 8
SHARDS = 3


def read(path):
    return json.loads(Path(path).read_text())


def freeze():
    assert not PLAN.exists()
    fixture()
    prefix, screen = read(PREFIX), read(SCREEN)
    assert screen['threshold_input'] == 'Original clean train only' and not screen['future_policy_observations']
    _, protocol = reference.checked()
    assert prefix['actual_completed'] == 140 and prefix['protocol'] == protocol['identity_sha256']
    cases = {r['case_id']: r for r in protocol['cases']}
    routed = {r['case']: r for r in prefix['rows']}
    native = reference.raw_roster()
    shards = sorted((ROUTER / 'development/texture_rank_router').glob('verified_shard?.json'))
    direct = {r['case_id']: r for path in shards for r in read(path)['rows']}
    assert len(shards) == 7 and len(direct) == 140 and cases.keys() == routed.keys() == native.keys() == direct.keys()
    files = {Path(__file__), BASE / 'REPLAY.sbatch', BASE / 'AUDIT.sbatch', PREFIX, SCREEN,
             reference.NATIVE, reference.PLAN, *shards, Path(sys.modules[Gate.__module__].__file__),
             Path(sys.modules[Gate.__base__.__module__].__file__)}
    locked = {}
    for cid, row in routed.items():
        case, source, new = cases[cid], native[cid], direct[cid]
        old_alarm = screen['rows'][cid]
        assert bool(new['success']) is row['success'] and bool(source['success']) is row['native_success']
        assert row['actions_sha256'] == new['executed_action_array_sha256']
        if row['mode'] == 'anchor':
            assert new['executed_action_array_sha256'] == source['executed_action_array_sha256']
            assert row['success'] is row['native_success']
            if old_alarm['archive_censored'] is None or old_alarm['archive_censored'] >= LAST_STEP:
                continue
        else:
            assert row['mode'] == 'donor' and case['suite'] == 'plus'
        selected = {'native': source, 'routed': new} if row['mode'] == 'donor' else {'native': source}
        receipts = {}
        for arm, result in selected.items():
            metadata = Path(result['metadata'])
            assert sha(metadata) == result['metadata_sha256']
            receipts[arm] = artifact(metadata.parent, bool(result['success']), result['steps'],
                                     result['executed_action_array_sha256'], case)
            files.update(metadata.parent / name for name in ('metadata.json', 'actions.npy', 'initial_sim_state.npy',
                         'raw_initial_state_guard.json', 'canonical_start_guard.json'))
        vendor = VENDOR / 'libero/libero'
        name = case['spec']['base_task_name']
        bddl = vendor / 'bddl_files/libero_10' / f'{name}.bddl'
        initial = vendor / 'init_files/libero_10' / f'{name}.pruned_init'
        files.update((bddl, initial, Path(case['canonical_start_reference'])))
        locked[cid] = dict(case=case, bddl=str(bddl), initial=str(initial), records=receipts)
    assert Counter(routed[cid]['mode'] for cid in locked) == {'donor': 18, 'anchor': 2}
    plan = dict(utc=now(), protocol=prefix['protocol'], cases=locked, shards=SHARDS,
                horizon=LAST_STEP, stride=STRIDE, thresholds='unchanged original clean training thresholds',
                selection='all direct donor routes and all identical anchor routes censored before the fixed horizon',
                new_training=False, new_policy_rollouts=False, formal_holdout_opened=False,
                sources={str(path): sha(path) for path in sorted(files)})
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)
    print('ROUTED_POSITION_REPLAY_LOCKED', plan['identity_sha256'], len(locked), flush=True)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert (plan['horizon'], plan['stride'], plan['shards']) == (LAST_STEP, STRIDE, SHARDS)
    assert all(sha(f) == h for f, h in plan['sources'].items())
    return plan


def simulate(entry, record, bands):
    import torch
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    case, folder = entry['case'], Path(record['path'])
    spec = case['spec']
    reference_start = read(case['canonical_start_reference'])
    initial = torch.load(entry['initial'], map_location='cpu', weights_only=False)[spec['init_state_id']]
    assert array_hash(np.asarray(initial, dtype=np.float64)) == read(folder / 'raw_initial_state_guard.json')['canonical_float64_sha256']
    commands = np.load(folder / 'actions.npy', allow_pickle=False)
    assert commands.shape == (record['steps'], 7) and np.isfinite(commands).all() and np.isin(commands[:, 6], (-1, 1)).all()
    archived_state = np.load(folder / 'initial_sim_state.npy', allow_pickle=False)
    env = ControlEnv(entry['bddl'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    try:
        seed = spec['policy_seed']
        np.random.seed(seed)
        torch.manual_seed(seed)
        env.seed(seed)
        env.reset()
        env.set_init_state(initial)
        for _ in range(10):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        delta = float(np.max(np.abs(env.sim.get_state().flatten() - archived_state)))
        assert delta < 1e-10
        proprio = np.r_[obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat'].copy()),
                       obs['robot0_gripper_qpos']].astype(np.float32)
        assert array_hash(proprio) == reference_start['proprio_sha256']
        gate = Gate(bands)
        samples = []
        for step, action in enumerate(commands):
            if step <= LAST_STEP and step % STRIDE == 0:
                xyz = np.asarray(obs['robot0_eef_pos'], dtype=np.float32)
                samples.append(dict(step=step, xyz=xyz.tolist(), **gate.observe(reference_start['instruction'], xyz)))
            obs, _, done, _ = env.step(action.tolist())
            if step < LAST_STEP:
                gate.record([bool(action[6] > 0)])
            if done:
                assert step + 1 == len(commands)
        assert bool(env.check_success()) is record['score']
        return dict(samples=samples, initial_sim_max_delta=delta, final_success=record['score'], steps=len(commands),
                    action_sha256=record['action_sha256'])
    finally:
        env.close()


def run(shard):
    from simulator_logging import prepare_simulator_logging

    assert 0 <= shard < SHARDS and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    plan = checked()
    job = os.environ['SLURM_JOB_ID']
    output = BASE / f'CPU_{job}_s{shard}'
    output.mkdir()
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / 'phase1/configs/libero')
    sys.path.insert(0, str(VENDOR))
    prepare_simulator_logging(output)
    bands = read(SCREEN)['bands']
    rows = {}
    for case in sorted(plan['cases'])[shard::SHARDS]:
        entry = plan['cases'][case]
        rows[case] = {arm: simulate(entry, record, bands) for arm, record in entry['records'].items()}
        print('ARCHIVED_POSITION_REPLAY', case, {arm: first(r) for arm, r in rows[case].items()}, flush=True)
    write(output / 'completed.json', dict(plan=plan['identity_sha256'], shard=shard, job=job, rows=rows))


def first(trace):
    return next((r['step'] for r in trace['samples'] if r['trigger']), None)


def audit(parent):
    plan = checked()
    query = ','.join(f'{parent}_{i}' for i in range(SHARDS))
    status = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', query,
                                      '-o', 'JobID,JobIDRaw,State,ExitCode'], text=True)
    jobs = {int(label.split('_')[1]): raw for label, raw, state, code in
            (line.split('|') for line in status.splitlines()) if (state, code) == ('COMPLETED', '0:0')}
    assert set(jobs) == set(range(SHARDS))
    traces = {}
    for shard, job in jobs.items():
        result = read(BASE / f'CPU_{job}_s{shard}/completed.json')
        assert (result['plan'], result['shard'], result['job']) == (plan['identity_sha256'], shard, job)
        assert set(result['rows']) == set(sorted(plan['cases'])[shard::SHARDS])
        traces.update(result['rows'])
    rows = []
    old = read(SCREEN)['rows']
    for route in read(PREFIX)['rows']:
        cid = route['case']
        previous = old[cid]
        native_warning = previous['first_warning']
        routed_warning = native_warning
        if cid in traces:
            actual = traces[cid]
            for arm, replayed in actual.items():
                receipt = plan['cases'][cid]['records'][arm]
                assert replayed['action_sha256'] == receipt['action_sha256'] and replayed['final_success'] is receipt['score']
                assert [s['step'] for s in replayed['samples']] == list(range(0, min(LAST_STEP + 1, receipt['steps']), STRIDE))
            censor = previous['archive_censored']
            native_warning = first(actual['native'])
            observed_end = min(censor, LAST_STEP) if censor is not None else LAST_STEP
            predicted = native_warning if native_warning is not None and native_warning <= observed_end else None
            assert predicted == previous['first_warning'], (cid, predicted, previous['first_warning'])
            routed_warning = first(actual['routed']) if 'routed' in actual else native_warning
        rows.append(dict(case=cid, category=route['category'], start_route=route['mode'],
                         native_success=route['native_success'], routed_success=route['success'],
                         original_alarm=previous['first_warning'], native_alarm=native_warning,
                         routed_alarm=routed_warning, replayed=cid in traces))
    assert len(rows) == 140
    counts = {}
    for name, subset in [('Clean', [r for r in rows if r['category'] == 'Clean']),
                         ('Plus', [r for r in rows if r['category'] != 'Clean']),
                         ('Start-routed Plus', [r for r in rows if r['start_route'] == 'donor']),
                         ('Background Textures', [r for r in rows if r['category'] == 'Background Textures']),
                         ('Sensor Noise', [r for r in rows if r['category'] == 'Sensor Noise'])]:
        out = Counter()
        for row in subset:
            for arm in ('native', 'routed'):
                alarm = row[f'{arm}_alarm']
                if alarm is None:
                    continue
                out[f'{arm}_alerts'] += 1
                out[f'{arm}_alerts_by64'] += int(alarm <= 64)
                out[f'{arm}_successful_alerts'] += int(row[f'{arm}_success'])
        counts[name] = dict(cases=len(subset), **out)
    output = BASE / 'verified.json'
    assert not output.exists()
    write(output, dict(utc=now(), plan=plan['identity_sha256'], jobs=jobs, counts=counts, rows=rows,
                       replayed_archived_trajectories=sum(len(v) for v in traces.values()), new_scored_rollouts=0,
                       optimizer_updates=0, formal_holdout_opened=False))
    print('ROUTED_POSITION_REPLAY_VERIFIED', counts, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest='command', required=True)
    command.add_parser('freeze')
    command.add_parser('run').add_argument('shard', type=int)
    command.add_parser('audit').add_argument('parent', type=int)
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze()
    elif args.command == 'run':
        run(args.shard)
    else:
        audit(args.parent)
