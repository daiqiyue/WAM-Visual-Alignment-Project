"""Locate each pot's physical transitions on the newly scored sensor rollout."""

import os
from pathlib import Path
import sys

import numpy as np

from v291_refresh_failure_physics import replay
from v33.common import ROOT, sha, write
from v227_clean_metric_geometry.depth import read
from simulator_logging import prepare_simulator_logging

HERE=Path(__file__).resolve().parent
W=HERE.parent


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    out=HERE/f"moka_ood_trace_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(replay.VENDOR))
    cid='plus_t08_c2_v0_i07'
    row,=(r for r in read(W/'grasp_aware_retrieval/direct_plan_7573692/plan.json')['cases']
          if r['case']['case_id']==cid)
    official=row['case']
    name=official['spec']['base_task_name']
    vendor=replay.VENDOR/'libero/libero'
    new_path,=HERE.glob(f'moka_direct_*/{cid}/verified.json')
    base_path=Path(row['base'])
    q1,q2=read(base_path),read(new_path)
    assert not q1['success'] and not q2['candidate'] and q1['initial']==q2['initial']
    for file in (base_path,new_path):
        assert sha(file.parent/'actions.npy')==read(file)['actions']
    np.testing.assert_array_equal(np.load(base_path.parent/'actions.npy')[:q2['cut']],
                                  np.load(new_path.parent/'actions.npy')[:q2['cut']])
    entry=dict(case=official,target='moka_pot_2',initial=str(vendor/'init_files/libero_10'/f'{name}.pruned_init'),
               bddl=str(vendor/'bddl_files/libero_10'/f'{name}.bddl'))
    stage={}
    for tag,path,value in [('base',base_path,q1),('phase_local',new_path,q2)]:
        f=out/f'{tag}_physics.json'
        proof=replay.simulate(entry,dict(path=str(path.parent),score=False,steps=value['steps'],
                                         action_sha256=value['actions']),f)
        d=read(f)
        placement={}
        for idx,g in enumerate(d['goals']):
            flags=[bool(r[-1][idx]) for r in d['samples']]
            placement['/'.join(g)]=dict(first=next((i for i,v in enumerate(flags) if v),None),terminal=flags[-1],
                                       by_cut=flags[q2['cut']])
        stage[tag]=dict(goals=placement,first_moka2_contact=proof['first_contact'],
                        stable_moka2_contact=proof['sustained_bilateral'],trace_sha256=sha(f))
    write(out/'verified.json',dict(case=cid,cut=q2['cut'],stages=stage,new_scores=0,
                                  sources={str(v):sha(v) for v in (base_path,new_path)}))
    print(stage,flush=True)


if __name__=='__main__':
    run()
