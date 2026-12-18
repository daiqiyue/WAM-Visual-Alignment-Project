"""Replay existing commands on all direct-development shared regressions."""

from argparse import ArgumentParser
from pathlib import Path
import json
import os
import sys

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.clean_appearance_router import official_failure_replay as mechanics
from .live import HERE, LOCK


PLAN = HERE / 'live_failure_replay_lock.json'
ARMS = ('retrieval', 'wait', 'source')


def freeze():
    results = HERE / 'direct_development.json'
    report = read(results)
    assert report['new_scored_rollouts'] == 120 and report['lock'] == sha(LOCK)
    reset = Path(read(LOCK)['reset'])
    raw = reset.with_name('resets.jsonl')
    assert sha(raw) == read(reset)['raw']
    cases = {row['case']: row['case_spec'] for row in map(json.loads, raw.read_text().splitlines())}
    chosen = [row for row in report['rows'] if row['category'] == 'Camera Viewpoints'
              and row['retrieval']['success'] and not (row['wait']['success'] or row['source']['success'])]
    assert len(chosen) == 3
    sources = [Path(__file__), HERE / 'LIVE_FAILURE_REPLAY.sbatch', Path(mechanics.__file__), LOCK,
               results, reset, raw]
    rows = []
    for row in chosen:
        actors = {}
        for arm in ARMS:
            path = Path(row[arm]['receipt'])
            meta = read(path)
            assert meta['case'] == row['case'] and meta['success'] == row[arm]['success']
            actions, initial = (path.with_name(name) for name in ('actions.npy', 'initial_sim_state.npy'))
            assert sha(actions) == meta['assets'][actions.name] and sha(initial) == meta['assets'][initial.name]
            actors[arm] = dict(receipt=str(path), actions=str(actions), initial=str(initial))
            sources.extend((path, actions, initial))
        rows.append(dict(case=cases[row['case']], arms=actors))
    write(PLAN, dict(sources={str(path): sha(path) for path in sources}, rows=rows,
                     scope='All shared regressions after both release controls', new_rollouts=0, training_inputs=0))
    print('Locked archived actions for all shared regressions', [row['case']['case_id'] for row in rows], flush=True)


def run():
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    plan = read(PLAN)
    assert all(sha(Path(path)) == digest for path, digest in plan['sources'].items())
    output = HERE / f"live_replay_CPU_{os.environ['SLURM_JOB_ID']}"
    output.mkdir()
    prepare_simulator_logging(output)
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    sys.path.insert(0, str(VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv

    torch.set_num_threads(1)
    outcomes = []
    for row in plan['rows']:
        result = {}
        for arm, source in row['arms'].items():
            trace = mechanics.replay(row['case'], source, ControlEnv)
            receipt = read(Path(source['receipt']))
            result[arm] = dict(trace, release_records=receipt.get('placement'))
        assert tuple(result[arm]['outcome'] for arm in ARMS) == (1, 0, 0)
        case_id = row['case']['case_id']
        outcomes.append(dict(case=case_id, task=row['case']['task_index'], arms=result))
        print('verified archived release progression', case_id, flush=True)
    write(output / 'verified.json', dict(lock=sha(PLAN), rows=outcomes, archived_action_replays=9,
                                        new_policy_rollouts=0, new_training_inputs=0))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[parser.parse_args().mode]()
