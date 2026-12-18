"""Reconcile a pending locked shard with an available, renderer-verified H100 slot."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from evaluation_placement import digest, inspect


def load(path):
    return json.loads(path.read_bytes())


def slots(node, cores):
    if node.get('State') not in ('MIXED','IDLE') or 'coe-gpu' not in node.get('Partitions','').split(','):
        return 0
    capacity=dict(x.split('=',1) for x in node['CfgTRES'].split(',') if '=' in x)
    allocated=dict(x.split('=',1) for x in node['AllocTRES'].split(',') if '=' in x)
    free_gpu=int(capacity.get('gres/gpu:h100',0))-int(allocated.get('gres/gpu:h100',0))
    free_memory=int(node['RealMemory'])-int(node['AllocMem'])-int(node.get('MemSpecLimit',0))
    free_cpu=int(node['CPUEfctv'])-int(node['CPUAlloc'])
    return max(0,min(free_gpu,free_cpu//cores,free_memory//(96*1024)))


def run(arm,shard,job):
    study = HERE.parents[1]/'teacher_mean_alignment'
    dev = study/'evaluations'/arm/'development'
    assert load(dev/'dispatch.json')['jobs'][str(shard)]==job
    if (dev/f'verified_shard{shard}.json').exists():
        return
    plan = load(dev/'plan.json')
    catalog = load(HERE.parent/'qualified_development_nodes.json')
    assert plan['protocol']==catalog['protocol_sha256'] and plan['renderer']==catalog['renderer_sha256']
    clean = load(study/'evaluations/mean_task/development/verified_shard0.json')
    assert clean['job']=='7545353' and len(clean['rows'])==20
    def pending():
        info,raw = inspect('job',job)
        if info.get('JobState')!='PENDING' or info.get('Reason') not in ('Priority','Resources'):
            return None
        gpu = HERE.parent/'renderer_recovery_7537568/GPU.sbatch'
        assert info['Command']==str(gpu) and f'{gpu} {arm} {shard} WorkDir=' in raw
        assert info['JobId']==job and info['UserId'].endswith(f'({os.getuid()})')
        assert info['Priority']!='0' and info['WorkDir']==str(HERE.parents[2])
        assert (info['Partition'],info['QOS'],info['Account'])==('coe-gpu','coe-ice','ece')
        resources=info['ReqTRES'].split(',')
        assert {'mem=96G','gres/gpu:h100=1'}.issubset(resources)
        if 'cpu=4' in resources:
            return None
        assert 'cpu=8' in resources
        return info['ReqNodeList']
    current=pending()
    if not current:
        return
    candidates=catalog['verified_by_shard'][str(shard)]
    assert current in candidates
    failed={load(p)['node'] for p in HERE.glob('*_failed_*/recovery.json')}
    nodes={n:inspect('node',n)[0] for n in candidates if n not in failed}
    assert current in nodes
    if slots(nodes[current],8)>0:
        print('Existing 8-CPU allocation can fit',job,current)
        return
    options=[]
    for node,desc in nodes.items():
        for cores in (8,4):
            free=slots(desc,cores)
            if free:
                options.append((cores,free,node))
                break
    if not options:
        print('No compatible verified slot',job)
        return
    cores,free,node=max(options)
    entry=candidates[node]
    assert all(digest(f)==h for f,h in entry['sources'].items())
    rows=load(Path(entry['proof']))['rows']
    assert [r['case_id'] for r in rows]==plan['cases'][20*shard:20*(shard+1)]
    assert all(r['protocol_sha256']==plan['protocol'] for r in rows)
    if pending()!=current:
        return
    change=['scontrol','update','JobId='+job,'ReqNodeList='+node]
    if cores==4:
        change.extend(['NumCPUs=4','CPUsPerTask=4','MinCPUsNode=4','TimeLimit=01:00:00','TimeMin=00:45:00'])
    result=subprocess.run(change,capture_output=True,text=True)
    after,_=inspect('job',job)
    record=dict(utc=datetime.now(timezone.utc).isoformat(),arm=arm,shard=shard,job=job,previous=current,
                node=node,free_at_readback=free,cpu=cores,previous_case_proof=entry,command=change,
                result=result.returncode,stderr=result.stderr,actual=after,eval_plan_sha256=digest(dev/'plan.json'))
    with (HERE/f'{job}_placement.jsonl').open('a') as f:
        f.write(json.dumps(record)+'\n')
    result.check_returncode()
    print(job,node,after.get('CPUs/Task'),after.get('JobState'))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('arm',choices=('mean_task','mean_teacher'))
    cli.add_argument('shard',choices=range(7),type=int)
    cli.add_argument('job')
    a=cli.parse_args()
    assert a.job.isdecimal()
    run(a.arm,a.shard,a.job)
