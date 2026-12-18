"""Locate the failure stage in each newly evaluated clean discordance."""

import csv
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from simulator_logging import prepare_simulator_logging
from v291_refresh_failure_physics.replay import ROOT, VENDOR, simulate
from research_week_20261204.acquisition_release.replay import event
from .full_panel import HERE, LOCK, locate, read, sha, write


def main(out):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0, str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    root = VENDOR/'libero/libero'
    old = HERE.parent/'initial_visual_grasp/results/paired_stages.csv'
    with old.open(newline='') as f:
        targets = {int(row['task']): row['target'] for row in csv.DictReader(f)
                   if row['arm']=='dino' and row['case'].startswith('clean_')}
    lock = read(LOCK)
    rows = []
    for case in lock['cases']:
        if case['suite'] != 'clean' or 'reuse' in case:
            continue
        path, retrieval = locate(case)
        native = case['reference']
        if native['success'] == retrieval['success']:
            continue
        name = case['spec']['base_task_name']
        target = targets[case['task_index']]
        entry = dict(case=case, target=target, initial=str(root/'init_files/libero_10'/f'{name}.pruned_init'),
                     bddl=str(root/'bddl_files/libero_10'/f'{name}.bddl'))
        histories = {
            'retrieval': (path.parent, retrieval['actions'], retrieval['metadata'], retrieval['steps'], retrieval['success']),
            'native': (Path(native['metadata']).parent, native['executed_action_array_sha256'],
                       native['metadata_sha256'], native['steps'], native['success'])}
        for arm,(folder,actions,meta,steps,success) in histories.items():
            assert sha(folder/'actions.npy') == actions and sha(folder/'metadata.json') == meta
            assert sha(folder/'initial_sim_state.npy') == retrieval['initial']
            with TemporaryDirectory() as tmp:
                trace_path = Path(tmp)/'trace.json'
                replay = simulate(entry, dict(path=str(folder), score=bool(success), steps=steps,
                                              action_sha256=actions), trace_path)
                trace = read(trace_path)
            assert replay['same_recorded_outcome']
            state = np.asarray([sample[-1] for sample in trace['samples']], dtype=bool)
            horizon = min(retrieval['horizon'], steps)
            grasps = {subject: event([s[1][i] for s in trace['samples']],
                                     [s[2][i] for s in trace['samples']])[1]
                      for i,subject in enumerate(trace['subjects']) if trace['movable'][i]}
            goals = [dict(predicate=g, first=replay['goal_steps'][i], at_horizon=bool(state[horizon,i]),
                          at_end=bool(state[-1,i])) for i,g in enumerate(trace['goals'])]
            rows.append(dict(case=case['case_id'], arm=arm, target=target, successes=success, steps=steps,
                             donor_horizon=retrieval['horizon'], grasps=grasps, goals=goals, actions=actions,
                             metadata=meta, replay=replay))
            print(case['case_id'], arm, success, goals, flush=True)
    assert len(rows) == 4
    write(out/'verified.json', dict(rows=rows, case_lock=sha(LOCK), target_proof=sha(old), plus_inputs=0,
                                   new_policy_rollouts=0, scope='All discordant newly evaluated clean starts'))


if __name__ == '__main__':
    main(Path(sys.argv[1]).absolute())
