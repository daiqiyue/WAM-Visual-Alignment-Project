"""Place an already submitted project shard on a strictly qualified, more available node."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
WEEK=HERE.parent
sys.path.insert(0,str(WEEK))
from evaluation_placement import digest,inspect,slots


def read(path):
    return json.loads(Path(path).read_bytes())


def move_if_waiting(arm,shard,job):
    study=WEEK.parent/'teacher_mean_alignment'
    dev=study/'evaluations'/arm/'development'
    dispatch=read(dev/'dispatch.json')
    assert dispatch['jobs'][str(shard)]==job
    if (dev/f'verified_shard{shard}.json').exists():return
    locked=read(dev/'plan.json')
    index=read(WEEK/'qualified_development_nodes.json')
    assert index['protocol_sha256']==locked['protocol'] and index['renderer_sha256']==locked['renderer']
    expected=str(WEEK/'renderer_recovery_7537568/GPU.sbatch')
    def pending():
        info,raw=inspect('job',job)
        if info.get('JobState')!='PENDING' or info.get('Reason')!='Resources':return None
        assert info['JobId']==job and info['UserId'].endswith(f'({os.getuid()})')
        assert info['Priority']!='0' and info['Command']==expected and f'{expected} {arm} {shard} WorkDir=' in raw
        assert (info['Partition'],info['QOS'],info['Account'])==('coe-gpu','coe-ice','ece')
        return info['ReqNodeList']
    current=pending()
    if not current:return
    paths=index['verified_by_shard'][str(shard)]
    assert current in paths
    before=slots(inspect('node',current)[0])
    failed={read(p)['node'] for p in HERE.glob('*_failed_*/recovery.json')}
    choices=[]
    for name,proof in paths.items():
        if name==current or name in failed:continue
        free=slots(inspect('node',name)[0])
        if free>before:choices.append((free,name,proof))
    if not choices:
        print('Keep existing request',job,'slots',before);return
    free,node,entry=max(choices,key=lambda x:x[:2])
    assert all(digest(p)==h for p,h in entry['sources'].items())
    proof=read(entry['proof'])
    assert [r['case_id'] for r in proof['rows']]==locked['cases'][20*shard:20*(shard+1)]
    assert all(r['protocol_sha256']==locked['protocol'] for r in proof['rows'])
    if pending()!=current:return
    result=subprocess.run(['scontrol','update','JobId='+job,'ReqNodeList='+node],capture_output=True,text=True)
    event=dict(utc=datetime.now(timezone.utc).isoformat(),arm=arm,shard=shard,job=job,
               previous=current,destination=node,available_slots=[before,free],previous_proof=entry,
               plan_sha256=digest(dev/'plan.json'),exit_code=result.returncode,stderr=result.stderr)
    with (HERE/f'{job}_placement.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
    result.check_returncode();print(job,arm,shard,current,'->',node,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=('mean_none','mean_task','mean_teacher'))
    parser.add_argument('shard',type=int,choices=range(7))
    parser.add_argument('job',type=str)
    args=parser.parse_args()
    assert args.job.isdecimal()
    move_if_waiting(args.arm,args.shard,args.job)
