"""Replay the fixed background subset for the two completed luminance interventions."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys
from unittest.mock import patch

from v33.common import ROOT, digest, now, sha, write
from v243_target_approach import replay as archive
from v253_dino_wrist_action_bias.paired_prefix import state_and_command
from v258_wrist_bias_background_replay.replay import replay
from v372_background_regression_replay.replay import IDENTITY, completed, milestones, stage
from .screen import read


BASE = Path(__file__).resolve().parent / 'background_replay'
PLAN = BASE / 'plan.json'
REFERENCE = BASE.parents[1] / 'v184_query_free_wrist_policy' / 'development'
ARMS = {
    'multiscale_luminance': BASE.parents[1] / 'v387_multiscale_luminance' / 'development',
    'clean_edge_restoration': BASE.parents[1] / 'v388_clean_edge_restoration' / 'development',
}


def freeze():
    assert not PLAN.exists()
    refs = read(archive.PLAN)
    files = [Path(__file__), BASE.parent / 'BACKGROUND_REPLAY_CPU.sbatch', archive.PLAN]
    for fn in (archive.Trace, replay, milestones, state_and_command):
        files.append(Path(sys.modules[fn.__module__].__file__))
    native, candidates, jobs = {}, {}, []
    for shard in range(1, 7):
        path = REFERENCE / f'verified_shard{shard}.json'
        files.append(path)
        native.update({r['case_id']: r for r in read(path)['rows'] if r['category'] == 'Background Textures'})
    for arm, directory in ARMS.items():
        summary = directory / 'paired.json'
        dispatch = directory / 'dispatch.json'
        shard_paths = [directory / arm / f'verified_shard{i}.json' for i in range(1, 7)]
        files.extend([summary, dispatch, *shard_paths])
        dispatch_jobs = read(dispatch)['arms'][arm]['jobs']
        scores = [read(path) for path in shard_paths]
        jobs.extend(str(v['job']) for v in scores)
        assert all(scores[i - 1]['job'] == dispatch_jobs[str(i)] for i in range(1, 7))
        rows = [r for score in scores for r in score['rows']]
        assert len({r['case_id'] for r in rows}) == len(rows) == 120
        summary_table = {r['case_id']: r for r in read(summary)['rows'][arm]}
        assert all(summary_table[r['case_id']]['executed_action_array_sha256'] == r['executed_action_array_sha256']
                   and summary_table[r['case_id']]['success'] == r['success'] for r in rows)
        candidates[arm] = {r['case_id']: r for r in rows if r['category'] == 'Background Textures'}
    assert len(jobs) == len(set(jobs)) == 12 and set(jobs) == completed(jobs).keys()
    assert len(native) == 40 and all(rows.keys() == native.keys() for rows in candidates.values())
    selected = []
    for case, row in native.items():
        record = refs['cases'][case]
        assert (row['steps'], bool(row['success']), row['executed_action_array_sha256']) == (
            record['steps'], record['success'], record['actions_sha256'])
        base = {k: record[k] for k in ('trace', 'init', 'bddl', 'raw', 'target')}
        for key in ('trace', 'init', 'bddl'):
            f = Path(base[key])
            assert sha(f) == refs['sources'][str(f)]
            files.append(f)
        arms = dict(native=row, **{arm: rows[case] for arm, rows in candidates.items()})
        starts = {}
        for arm, result in arms.items():
            assert all(result[k] == row[k] for k in IDENTITY)
            folder, starts[arm], *_ = state_and_command(result)
            files.extend(folder / name for name in ('actions.npy', 'initial_sim_state.npy',
                         'canonical_start_guard.json', 'metadata.json'))
        assert all(start == starts['native'] for start in starts.values())
        selected.append(dict(case=case, task=row['task_index'], base=base, arms=arms))
    assert Counter(r['task'] for r in selected) == {task: 4 for task in range(10)}
    p = dict(utc=now(), scope='all 40 fixed background trials', rows=selected,
             new_rollouts=0, optimizer_updates=0, sources={str(f): sha(f) for f in sorted(set(files))})
    p['identity_sha256'] = digest(p)
    BASE.mkdir(exist_ok=True)
    write(PLAN, p)
    print('LOCKED_FULL_BACKGROUND_PHYSICS', p['identity_sha256'], flush=True)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(file) == checksum for file, checksum in p['sources'].items())
    return p


def run(task):
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    p = checked()
    dirpath = BASE / f"CPU_{os.environ['SLURM_JOB_ID']}_{task}"
    dirpath.mkdir()
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / 'phase1/configs/libero')
    sys.path.insert(0, str(archive.VENDOR))
    prepare_simulator_logging(dirpath)
    from libero.libero.envs.env_wrapper import ControlEnv

    capture_type = archive.Trace
    rows = []
    for case in (r for r in p['rows'] if r['task'] == task):
        original, arms = case['base'], case['arms']
        trace = read(original['trace'])
        values = {'native': milestones(trace['samples'], trace['subjects'], trace['movable'], trace['goals'], arms['native'])}
        for arm in ARMS:
            row = arms[arm]
            if row['executed_action_array_sha256'] == arms['native']['executed_action_array_sha256']:
                assert (row['steps'], row['success']) == (arms['native']['steps'], arms['native']['success'])
                values[arm] = dict(values['native'], reused_identical_native_commands=True)
                continue
            captured = []

            class Capture(capture_type):
                def __init__(self, env):
                    super().__init__(env)
                    captured.append(self)

            env = ControlEnv(original['bddl'], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
            try:
                with patch.object(archive, 'Trace', Capture):
                    result = replay(env, original, row)
            finally:
                env.close()
            (trace_new,) = captured
            assert trace_new.names == trace['subjects'] and trace_new.goals == trace['goals']
            assert trace_new.subject_bodies == trace['subject_bodies'] and result['start_max_abs'] <= 1e-10
            values[arm] = milestones(trace_new.samples, trace_new.names, trace_new.movable, trace_new.goals, row)
            assert values[arm]['first_goal_true'] == result['first_goal_true']
        labels = {arm: stage(x) for arm, x in values.items()}
        rows.append(dict(case=case['case'], task=task, values=values, stages=labels))
        print('REPLAYED_BACKGROUND', case['case'], labels, flush=True)
    assert len(rows) == 4
    write(dirpath / 'completed.json', dict(utc=now(), plan=p['identity_sha256'], task=task, rows=rows))


def audit(job):
    p = checked()
    runs = completed([job])
    assert set(runs) == {f'{job}_{i}' for i in range(10)}
    records, files = {}, {}
    for task in range(10):
        path = BASE / f"CPU_{runs[f'{job}_{task}']}_{task}/completed.json"
        part = read(path)
        assert part['plan'] == p['identity_sha256'] and part['task'] == task
        assert len(part['rows']) == 4
        files[str(path)] = sha(path)
        records.update({r['case']: r for r in part['rows']})
    assert len(records) == 40 and records.keys() == {r['case'] for r in p['rows']}
    for expected in p['rows']:
        row = records[expected['case']]
        assert row['task'] == expected['task']
        for arm, value in row['values'].items():
            scored = expected['arms'][arm]
            assert (value['steps'], value['success']) == (scored['steps'], bool(scored['success']))
            assert stage(value) == row['stages'][arm]
    summary = {}
    for arm in ('native', *ARMS):
        gains = [r['case'] for r in records.values() if r['values'][arm]['success'] and not r['values']['native']['success']]
        losses = [r['case'] for r in records.values() if not r['values'][arm]['success'] and r['values']['native']['success']]
        summary[arm] = dict(all_stages=dict(Counter(r['stages'][arm] for r in records.values())), gains=gains,
                            losses=losses, loss_stages=dict(Counter(records[k]['stages'][arm] for k in losses)))
    write(BASE / 'verified.json', dict(utc=now(), plan=p['identity_sha256'], summary=summary, sources=files,
                                      records=records, optimizer_updates=0, new_rollouts=0))
    print(summary, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('freeze', 'run', 'audit'))
    cli.add_argument('arg', nargs='?')
    args = cli.parse_args()
    if args.mode == 'freeze':
        freeze()
    elif args.mode == 'run':
        run(int(args.arg))
    else:
        audit(args.arg)
