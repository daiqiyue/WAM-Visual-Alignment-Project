"""Localize the one clean outcome difference from archived grasp-alignment actions."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import ROOT,digest,now,sha,write
from v121_adapter_interpolation import evaluation
from v160_control_change_replay import replay_pairs as engine
from v160_control_change_replay.readback import first_clean_object,milestones

BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'
ORIGINAL=ROOT/'alignment/v159_carried_region_alignment/development'
ARMS=('detached','aligned')
read=engine.read


def freeze():
    assert not PLAN.exists()
    pair=ORIGINAL/'clean_full_paired_readback.json'; matched=read(pair)
    assert matched['n']==20 and matched['no_new_rollouts'] and matched['changes']=={'same':19,'gain':1}
    assert all(sha(k)==v for k,v in matched['sources'].items())
    change,=[r for r in matched['rows'] if r['transition']!='same']; assert change['paired_initial_condition_verified']
    case_id=change['case_id']; _,protocol=evaluation.checked(); case,=[r for r in protocol['cases'] if r['case_id']==case_id and r['suite']=='clean']
    sources=[Path(__file__),pair,evaluation.MANIFEST,Path(engine.__file__),Path(engine.meter.__file__),BASE/'REPLAY_GPU.sbatch']
    records={}
    for arm in ARMS:
        p=ORIGINAL/arm/'verified_shard0.json'; sources.append(p)
        row,=[r for r in read(p)['rows'] if r['case_id']==case_id]
        records[arm]={case_id:engine.record(row,case,protocol['identity_sha256'])}
    plan=dict(utc=now(),protocol=protocol['identity_sha256'],records=records,paired_clean={case_id:case_id},
              selected_scope='sole change in the fixed 20 clean cases',existing_rollouts_only=True,policy_inference=False,
              movement_threshold_metres=.02,sources={str(f):sha(f) for f in sources})
    plan['identity_sha256']=digest(plan);write(PLAN,plan)
    print(case_id,flush=True)


def summarize():
    source=BASE/'verified.json'; d=read(source);assert d['new_scored_rollouts']==d['training_updates']==0
    case,=d['paired_clean'].keys(); a,b=(d['results'][arm]['results'][case] for arm in ARMS)
    x,y=a['telemetry'],b['telemetry'];assert x['goals']==y['goals'] and x['initial_goals']==y['initial_goals']
    assert x['subject_bodies']==y['subject_bodies'] and np.array_equal(x['initial_subject_xyz'],y['initial_subject_xyz'])
    obj=first_clean_object(y);assert obj and a['success'] is False and b['success'] is True
    out=dict(utc=now(),case_id=case,subject=obj,initial_exact=True,control=milestones(a,obj),aligned=milestones(b,obj),
             result_sha256=sha(source),new_scored_rollouts=0,training_updates=0)
    dest=BASE/'paired_mechanics.json';assert not dest.exists();write(dest,out);print(out,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__);parser.add_argument('--freeze',action='store_true');parser.add_argument('--verify');a=parser.parse_args()
    if a.freeze:freeze()
    else:
        with patch.multiple(engine,BASE=BASE,PLAN=PLAN):
            if a.verify: engine.verify(a.verify);summarize()
            else: engine.run()
