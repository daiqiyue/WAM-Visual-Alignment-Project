"""Distance and gripper command around an uncompleted placement goal in archived trajectories."""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
WEEK=HERE.parent
ALIGN=WEEK.parent
ROOT=ALIGN.parent
MECH=WEEK/'background_mechanics'
CUTOFF=.02


def read(p):
    return json.loads(Path(p).read_bytes())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def selection(cohort):
    folder=MECH/(cohort+'_report')
    audit=read(folder/'verified.json')
    assert sha(folder/'cases.csv')==audit['outputs']['cases.csv']
    calls={}
    pairs=[]
    for case in rows(folder/'cases.csv'):
        if case['stage'] not in ('no_finger_contact','contact_without_sustained_bilateral'):
            continue
        assert case['paired_clean_success']=='1' and '|' not in case['earliest_goals']
        for cid in [case['case'],case['clean']]:
            key=(case['arm'],cid,case['earliest_goals'])
            calls[key]=True
        pairs.append(case)
    return calls,pairs


def run(cohort, task, out):
    from simulator_logging import prepare_simulator_logging
    from v243_target_approach import replay
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['MUJOCO_GL']=='disable'
    output=out/f'task_{task:02d}';output.mkdir()
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(replay.VENDOR))
    prepare_simulator_logging(output)
    from libero.libero.envs.env_wrapper import ControlEnv
    calls,_=selection(cohort)
    protocol=read(ALIGN/'v110_key_selected_evaluation/evaluation_protocol.json')
    specs={c['case_id']:c for c in protocol['cases']}
    plan=read(MECH/'plan.json')
    receipt,=(MECH/cohort).glob(f'task_{task:02d}_*/completed.json')
    proof=read(receipt)
    assert proof['plan']==sha(MECH/'plan.json') and sha(receipt.with_name('goals.csv'))==proof['goals_sha256']
    metadata={}
    for arm in plan['cohorts'][cohort]:
        for file in (ALIGN/'teacher_mean_alignment/evaluations'/arm/'development').glob('verified_shard*.json'):
            for row in read(file)['rows']:
                metadata[arm,row['case_id']]=row
    traces={(r['arm'],r['case']):r for r in proof['traces']}
    findings=[]
    for arm,cid,goal in sorted(calls):
        if specs[cid]['task_index']!=task:
            continue
        record=metadata[arm,cid]
        assert sha(record['metadata'])==record['metadata_sha256']
        folder=Path(record['metadata']).parent;trace=traces[arm,cid]
        assert trace['actions']==record['executed_action_array_sha256'] and record['success']==trace['success']
        data=Path(trace['trace']).read_bytes()
        if trace['trace'].endswith('.gz'):
            data=gzip.decompress(data)
        assert hashlib.sha256(data).hexdigest()==trace['raw_sha256']
        decoded=json.loads(data)
        goal_index=[' '.join(g) for g in decoded['goals']].index(goal)
        target=decoded['subject_bodies'][decoded['goals'][goal_index][1]]
        spec=specs[cid]; base=spec['spec']['base_task_name']
        assets=replay.VENDOR/'libero/libero'
        bounds=[]
        class MeasuredTarget(replay.Target):
            def distance(self, data):
                result=super().distance(data);bounds.append(result)
                return result
        with TemporaryDirectory(dir=output) as tmp:
            path=Path(tmp)/'trace.json';path.write_bytes(data)
            rec=dict(case=spec,actions=folder/'actions.npy',actions_sha256=trace['actions'],steps=trace['steps'],
                init=assets/'init_files/libero_10'/(base+'.pruned_init'),raw=read(folder/'raw_initial_state_guard.json')['canonical_float64_sha256'],
                initial=folder/'initial_sim_state.npy',trace=path,target=target,success=record['success'])
            env=ControlEnv(str(assets/'bddl_files/libero_10'/(base+'.bddl')),has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
            try:
                with patch.object(replay,'Target',MeasuredTarget):
                    measured=replay.simulate(rec,env)
            finally:
                env.close()
        d=np.asarray(bounds)
        commands=np.load(rec['actions'],allow_pickle=False)
        assert len(d)==len(commands)+1 and np.isin(commands[:,6],[-1,1]).all()
        # At each post-action position, use the gripper command that produced that step.
        closed=commands[:,6]>0
        close_enough=d[1:,3]<CUTOFF
        both_far=d[:,2].min()>CUTOFF
        both_near=d[:,3].min()<CUTOFF
        single_far=d[:,0].min()>CUTOFF
        single_near=d[:,1].min()<CUTOFF
        assert np.all(d[0,:]>CUTOFF)
        j=decoded['subjects'].index(target)
        touches=np.array([s[1][j] for s in decoded['samples'][1:]])
        triple=np.lib.stride_tricks.sliding_window_view((touches==3)&closed,3).all(axis=1).any()
        findings.append(dict(arm=arm,case=cid,goal=goal,target=target,success=trace['success'],
            target_achieved_at_end=decoded['samples'][-1][-1][goal_index],any_pad='outside' if single_far else 'within' if single_near else 'ambiguous',
            both_pads='outside' if both_far else 'within' if both_near else 'ambiguous',
            min_both_lower_cm=float(d[:,2].min()*100),min_both_upper_cm=float(d[:,3].min()*100),
            near_while_closed=int((close_enough&closed).sum()),near_while_open=int((close_enough&~closed).sum()),
            touched=int((touches!=0).any()),sustained=int(triple),steps=trace['steps'],actions_sha256=trace['actions'],
            max_position_error=measured['positions_max_abs_m'],start_error=measured['start_state_max_abs']))
        print(arm,cid,goal,findings[-1]['both_pads'],flush=True)
    (output/'completed.json').write_text(json.dumps(dict(task=task,cohort=cohort,rows=findings,
        selection_sha256=sha(MECH/(cohort+'_report')/'cases.csv'),replay_receipt_sha256=sha(receipt),rule_sha256=sha(HERE/'plan.md')),indent=2))


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]))
