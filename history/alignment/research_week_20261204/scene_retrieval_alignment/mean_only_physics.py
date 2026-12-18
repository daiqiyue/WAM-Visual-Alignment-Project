"""Replay all matched OOD losses of visual retrieval without adding scores."""

from collections import Counter
import csv
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from simulator_logging import prepare_simulator_logging
from v291_refresh_failure_physics.replay import ROOT,VENDOR,simulate
from research_week_20261204.acquisition_release.replay import event
from . import full_panel
from . import mean_control

HERE = full_panel.HERE
SOURCE = HERE/'mean_control_results/verified.json'


def summarize_goals(trace):
    subjects = {b:(i,b) for i,b in enumerate(trace['subjects']) if trace['movable'][i]}
    stages = []
    for i,predicate in enumerate(trace['goals']):
        samples = trace['samples']
        flags = [bool(s[-1][i]) for s in samples]
        first = next((k for k,v in enumerate(flags) if v),None)
        body = trace['subject_bodies'][predicate[1]]
        sample = subjects.get(body)
        sustained = None
        if sample is not None:
            j,_ = sample
            sustained = event([s[1][j] for s in samples],[s[2][j] for s in samples])[1]
        if flags[-1]:
            stage = 'complete'
        elif first is not None:
            stage = 'lost_predicate'
        elif predicate[0] not in ('in','on') or sample is None:
            stage = 'fixture'
        elif sustained is None:
            stage = 'before_sustained_grasp'
        else:
            stage = 'after_grasp_before_placement'
        stages.append(dict(predicate=predicate,first=first,success=flags[-1],sustained_grasp=sustained,stage=stage))
    return stages


def run(task,out):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    dest = out/f'task_{task}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    sys.path.insert(0,str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    root = VENDOR/'libero/libero'
    targets = full_panel.W/'initial_visual_grasp/results/paired_stages.csv'
    with targets.open(newline='') as f:
        target, = [r['target'] for r in csv.DictReader(f) if r['arm']=='dino' and r['case'].startswith('clean_')
                   and int(r['task'])==task]
    source = full_panel.read(SOURCE)
    old = {r['case']:r for r in source['rows'] if r['task']==task and r['category']!='Clean' and r['mean']>r['retrieval']}
    cache, rows = {},[]
    for c in full_panel.read(full_panel.LOCK)['cases']:
        cid = c['case_id']
        if cid not in old:
            continue
        name = c['spec']['base_task_name']
        entry = dict(case=c,target=target,initial=str(root/'init_files/libero_10'/f'{name}.pruned_init'),
                     bddl=str(root/'bddl_files/libero_10'/f'{name}.bddl'))
        mean, mean_result = mean_control.verified(c)
        dino, dino_result = full_panel.locate(c)
        assert mean_result['success']==1 and dino_result['success']==0
        assert mean_result['initial']==dino_result['initial']==c['start_files']['initial_sim_state.npy']
        stages = {}
        for arm,path,trial in [('dino',dino,dino_result),('mean',mean,mean_result)]:
            key = (trial['actions'],trial['initial'],trial['success'])
            if key not in cache:
                with TemporaryDirectory() as tmp:
                    trace = Path(tmp)/'trace.json'
                    result = simulate(entry,dict(path=str(path.parent),score=bool(trial['success']),steps=trial['steps'],
                                                 action_sha256=trial['actions']),trace)
                    assert result['same_recorded_outcome']
                    state = full_panel.read(trace)
                    cache[key] = dict(goals=summarize_goals(state), replay=result)
            stages[arm] = dict(**cache[key], donor=trial['source'], actions=trial['actions'])
        rows.append(dict(case=cid,task=task,init=c['spec']['init_state_id'],stages=stages))
        print(cid,[x['stage'] for x in stages['dino']['goals']],flush=True)
    assert len(rows)==len(old)
    full_panel.write(dest/'verified.json',dict(rows=rows,replayed=len(cache),paired_results=full_panel.sha(SOURCE)))


def seal(out):
    rows = []
    count = 0
    for t in (4,6,8):
        d = full_panel.read(out/f'task_{t}/verified.json')
        assert d['paired_results']==full_panel.sha(SOURCE)
        rows.extend(d['rows'])
        count += d['replayed']
    assert {r['case'] for r in rows}==set(full_panel.read(SOURCE)['tables']['OOD']['vision_vs_mean']['losses'])
    assert len(rows)==9
    stages = Counter(g['stage'] for r in rows for g in r['stages']['dino']['goals'] if not g['success'])
    full_panel.write(out/'verified.json',dict(rows=rows, failed_goal_stages=dict(stages), physical_replays=count,
                                             new_policy_rollouts=0, plus_training_inputs=0))
    print(dict(stages),flush=True)


if __name__=='__main__':
    out = Path(sys.argv[2]).absolute()
    if sys.argv[1]=='seal':
        seal(out)
    else:
        run(int(sys.argv[1]),out)
