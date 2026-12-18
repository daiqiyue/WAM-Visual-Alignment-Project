"""Register a second disjoint phase of the exact same original clean trajectories."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

from v33.common import ROOT,digest,now,sha,write
from v164_clean_object_registration import probe
from v165_clean_transport_registration import extend
from v169_clean_object_coverage import collect as previous
from v170_clean_motion_presence.probe import sources as baseline_receipts
from v174_clean_motion_onset_pairs import mine


BASE=Path(__file__).resolve().parent
DESIGN=BASE/'design.json'
FIRST=ROOT/'alignment/v174_clean_motion_onset_pairs'/'plan.json'
read=mine.read


def offset_grid(*args):
    # This signature occurs only at the recorded-frame selection in replay().
    if len(args)==3 and args[0]==0 and args[2]==probe.STRIDE:
        return range(4,args[1],args[2])
    return range(*args)


def raw_status(job):
    return subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode'],text=True).splitlines()


def plan_path(task):
    return BASE/f'plan_{task}.json'


def freeze():
    assert not DESIGN.exists() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    fixed=read(FIRST); original,_=baseline_receipts(); assert fixed['original_clean_only'] and len(original)==10
    files=[Path(__file__),FIRST,Path(probe.__file__),Path(extend.__file__),Path(mine.__file__)]
    tasks={}
    for task,p in sorted(original.items()):
        prior=read(p); job=prior['job']; assert raw_status(job).count(f'{job}|COMPLETED|0:0')==1
        assert prior['original_clean_only'] and prior['no_training'] and prior['novel_policy_rollouts']==0
        if task in ('t03','t07'):
            location=extend.PLAN
            name={'t03':'moka','t07':'basket'}[task]
        else:
            location=previous.plan_path({'task':task});name=task
        plan=read(location);assert prior['plan']==plan['identity_sha256']
        accepted={v['episode']:v['split'] for v in prior['results']}; definition=plan['tasks'][name]
        records=[r for r in definition['records'] if r['episode'] in accepted]
        assert {r['episode']:r['split'] for r in records}==accepted
        new=dict(task=task,tasks={task:dict(bddl=definition['bddl'],records=records)},
                 original_clean_only=True,only_original_clean=True,settings=plan['settings'],admission=plan['admission'],
                 offset=4,period=8,sources={str(f):sha(f) for f in (p,location,Path(probe.__file__),Path(extend.__file__),Path(__file__))})
        new['identity_sha256']=digest(new); write(plan_path(task),new)
        tasks[task]=dict(original=str(p),new_plan=str(plan_path(task)),new_plan_sha256=sha(plan_path(task)),episodes=len(accepted));files.extend((p,location))
    assert all(offset_grid(0,n,8)==range(4,n,8) for n in (15,55,300))
    assert offset_grid(4)==range(4) and offset_grid(1,9)==range(1,9)
    assert len(tasks)==10 and all(x['episodes'] for x in tasks.values())
    plan=dict(utc=now(),tasks=tasks,sources={str(f):sha(f) for f in files},direct_clean_only=True,
              distinct_origins='frame modulo 8 is 0 for archived, 4 for new',shared_writes=0)
    plan['identity_sha256']=digest(plan);write(DESIGN,plan)
    print({k:v['episodes'] for k,v in tasks.items()},flush=True)


def expected():
    p=read(DESIGN);assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in p['sources'].items()) and p['direct_clean_only']
    return p


def render():
    p=expected();task=f"t{int(os.environ['SLURM_ARRAY_TASK_ID']):02d}"; target=plan_path(task)
    assert sha(target)==p['tasks'][task]['new_plan_sha256'] and probe.STRIDE==8
    with patch.multiple(extend,BASE=BASE,PLAN=target),patch.object(probe,'range',offset_grid,create=True):
        extend.run(task)


def audit(array):
    import pandas as pd

    p=expected(); specs={r['episode_index']:r for r in read(mine.SPLIT)['episodes']}; archived=read(FIRST)
    all_rows={'train':[],'validation':[]}; sources={str(DESIGN):sha(DESIGN)}; statuses={}
    for task,r in p['tasks'].items():
        index=int(task[1:]); want=f'{array}_{index}'
        actual=subprocess.check_output(['sacct','-X','-n','-P','-j',want,'-o','JobID,State,ExitCode'],text=True).splitlines()
        observed=[s for s in actual if s.startswith(want+'|')]
        orig=Path(r['original']); original=read(orig); spec=read(plan_path(task)); new_receipt=None; new={}
        if observed==[f'{want}|COMPLETED|0:0']:
            choices=[f/'completed.json' for f in BASE.glob(f'{task}_*') if (f/'completed.json').is_file()]
            new_receipt,=[f for f in choices if read(f)['plan']==spec['identity_sha256']]
            recent=read(new_receipt);assert recent['original_clean_only'] and recent['no_training'] and recent['novel_policy_rollouts']==0
            new={r['episode']:r for r in recent['results']}
            assert {r['episode'] for r in recent['results']+recent['rejected']}=={r['episode'] for r in original['results']}
            sources[str(new_receipt)]=sha(new_receipt)
        statuses[task]=dict(scheduler=observed,earlier_episodes=len(original['results']),new_episodes=len(new),accepted_render_now=0)
        records={v['episode']:v for v in spec['tasks'][task]['records']}
        for v in original['results']:
            ep=v['episode']; old_file=orig.parent/f'episode_{ep}.json'; old_rows=read(old_file)
            assert sha(old_file)==v['sha256']; assert all(s['frame']%8==0 for s in old_rows['rows'])
            sources[str(old_file)]=sha(old_file)
            combined=old_rows['rows']
            if ep in new:
                assert new_receipt is not None
                f=new_receipt.parent/f'episode_{ep}.json'; evidence=read(f)
                assert sha(f)==new[ep]['sha256'] and evidence['episode']==ep and evidence['split']==old_rows['split']
                assert set(s['frame'] for s in evidence['rows'])==set(range(4,records[ep]['clean_steps'],8))
                statuses[task]['accepted_render_now']+=1;sources[str(f)]=sha(f)
                combined=sorted(combined+evidence['rows'],key=lambda row:row['frame'])
            state_file=ROOT/records[ep]['original_parquet'];assert sha(state_file)==records[ep]['parquet_sha256'];sources[str(state_file)]=sha(state_file)
            x=pd.read_parquet(state_file,columns=['observation.state','frame_index']);po=np.stack(x['observation.state'])
            assert np.array_equal(x['frame_index'].to_numpy(),np.arange(len(po))) and len(po)==specs[ep]['length']
            all_rows[old_rows['split']].extend(mine.candidates(dict(old_rows,rows=combined),specs[ep],po))
    pairs={};counts={}
    for split,rows in all_rows.items():
        pairs[split],edges=mine.pair(rows)
        counts[split]=dict(**mine.measure(pairs[split]),eligible_pairs=edges)
        assert len(pairs[split])>=archived['metrics'][split]['pairs']
    out=BASE/'verified.json'; assert not out.exists()
    write(out,dict(utc=now(),split_preserved=True,old_plan_sha256=sha(FIRST),new_array=array,
                   old_counts=archived['metrics'],new_counts=counts,tasks=statuses,
                   all_shards_verified=all(v['new_episodes'] for v in statuses.values()),
                   no_shared_assets=True,no_policy_updates=True,new_rollouts=0,sources=sources))
    new_plan=dict(utc=now(),limits=dict(zip(mine.FIELDS,mine.LIMITS.tolist(),strict=True)),rows=pairs,metrics=counts,
                  original_clean_only=True,expanded_evidence=sha(out),sources={str(out):sha(out),**sources})
    new_plan['identity_sha256']=digest(new_plan);write(BASE/'paired_plan.json',new_plan)
    print(counts,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('mode',choices=('freeze','render','audit'));p.add_argument('--array');a=p.parse_args()
    if a.mode=='freeze':freeze()
    elif a.mode=='render':render()
    else:audit(a.array)
