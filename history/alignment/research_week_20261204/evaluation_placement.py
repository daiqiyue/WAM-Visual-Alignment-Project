"""Move an existing, resource-blocked evaluation to an idle slot on a validated node."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / 'teacher_mean_alignment'
ROOT = STUDY.parents[1]
SCRIPT = STUDY / 'EVAL_GPU.sbatch'
DISPATCH = {'mean_none':'7296336', 'mean_task':'7296339', 'mean_teacher':'7296342'}
PRIMARY = 'compute-node'


def read(path):
    return Path(path).read_bytes()


def digest(path):
    return hashlib.sha256(read(path)).hexdigest()


def inspect(kind, identifier):
    result = subprocess.run(['scontrol','show',kind,identifier,'-o'],capture_output=True,text=True,timeout=20)
    if result.returncode or not result.stdout.strip():
        return {}, ''
    return dict(token.split('=',1) for token in result.stdout.split() if '=' in token), result.stdout


def eligible(fields, raw, job, arm, shard):
    suffix = f'{SCRIPT} {arm} {shard}'
    submission = re.search(r'\bSubmitLine=(.*?) WorkDir=', raw)
    return bool(job.isdecimal() and submission and submission[1].endswith(' '+suffix)
        and fields.get('JobId')==job and fields.get('JobState')=='PENDING' and fields.get('Reason')=='Resources'
        and fields.get('Priority')!='0' and fields.get('UserId','').endswith(f'({os.getuid()})')
        and fields.get('Command')==str(SCRIPT) and fields.get('WorkDir')==str(ROOT)
        and fields.get('ReqNodeList')==PRIMARY and fields.get('Partition')=='coe-gpu'
        and fields.get('QOS')=='coe-ice' and fields.get('Account')=='ece' and fields.get('TimeLimit')=='00:45:00'
        and {'cpu=8','mem=96G','gres/gpu:h100=1','node=1'}.issubset(fields.get('ReqTRES','').split(',')))


def slots(node):
    if 'coe-gpu' not in node.get('Partitions','').split(',') or node.get('State') not in ('MIXED','IDLE'):
        return 0
    total = dict(pair.split('=',1) for pair in node['CfgTRES'].split(',') if '=' in pair)
    used = dict(pair.split('=',1) for pair in node.get('AllocTRES','').split(',') if '=' in pair)
    return max(0,min((int(node['CPUEfctv'])-int(node['CPUAlloc']))//8,
        (int(node['RealMemory'])-int(node['AllocMem'])-int(node.get('MemSpecLimit',0)))//(96*1024),
        int(total.get('gres/gpu:h100',0))-int(used.get('gres/gpu:h100',0))))


def check_arm(arm, catalog, record, apply):
    base = STUDY/'evaluations'/arm/'development'
    if (base/'summary.json').exists():
        return True
    if not (base/'dispatch.json').exists():
        return False
    dispatch = json.loads(read(base/'dispatch.json'))
    assert dispatch['cpu_job']==DISPATCH[arm]
    if 'terminal' in dispatch['status']:
        raise RuntimeError(f'{arm}: {dispatch["status"]}')
    plan = json.loads(read(base/'plan.json'))
    assert plan['arm']==arm and plan['protocol']==catalog['protocol_sha256'] and plan['renderer']==catalog['renderer_sha256']
    assert plan['point']['step']==30000 and plan['exposed_development_only']
    for shard,job in dispatch['jobs'].items():
        assert shard in {str(n) for n in range(7)} and job.isdecimal()
        if (base/f'verified_shard{shard}.json').exists():
            continue
        fields,raw=inspect('job',job)
        if not eligible(fields,raw,job,arm,shard):
            continue
        primary,_=inspect('node',PRIMARY)
        if not primary or slots(primary)>0:
            continue
        candidates=[]
        for name,proof in catalog['verified_by_shard'][shard].items():
            if name==PRIMARY:
                continue
            assert re.fullmatch(r'atl1-[0-9-]+',name)
            node,_=inspect('node',name)
            available=slots(node)
            if available:
                candidates.append((available,name,proof))
        if not candidates:
            continue
        available,name,proof=max(candidates,key=lambda choice:(choice[0],choice[1]))
        assert all(digest(path)==expected for path,expected in proof['sources'].items())
        old=json.loads(read(proof['proof']))
        assert old['job']==proof['job'] and [r['case_id'] for r in old['rows']]==plan['cases'][20*int(shard):20*(int(shard)+1)]
        assert all(r['protocol_sha256']==plan['protocol'] for r in old['rows'])
        fields,raw=inspect('job',job)
        if not eligible(fields,raw,job,arm,shard):
            continue
        event=dict(utc=datetime.now(timezone.utc).isoformat(),arm=arm,shard=shard,job=job,primary=PRIMARY,
            primary_cpu_free=int(primary['CPUEfctv'])-int(primary['CPUAlloc']),destination=name,
            slots_at_readback=available,previous_verified_job=proof['job'],plan_sha256=digest(base/'plan.json'))
        if apply:
            result=subprocess.run(['scontrol','update','JobId='+job,'ReqNodeList='+name],capture_output=True,text=True,timeout=20)
            event.update(exit_code=result.returncode,stderr=result.stderr)
        record(event)
    return False


def main(apply):
    index=HERE/'qualified_development_nodes.json'
    expected=json.loads(read(HERE/'evaluation_placement_lock.json'))
    assert digest(index)==expected['catalog'] and digest(__file__)==expected['code']
    catalog=json.loads(read(index))
    if not apply:
        for arm in DISPATCH:
            check_arm(arm,catalog,print,False)
        print('Read-only check complete.',flush=True)
        return
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    out=HERE/('placement_CPU_'+os.environ['SLURM_JOB_ID'])
    out.mkdir(exist_ok=True)
    with (HERE/'evaluation_placement.lock').open('a') as lock,(out/'changes.jsonl').open('a',buffering=1) as stream:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def record(event):
            stream.write(json.dumps(event)+'\n')
            print(event,flush=True)
        finish=time.monotonic()+17*3600
        while time.monotonic()<finish:
            try:
                finished=[check_arm(arm,catalog,record,True) for arm in DISPATCH]
                if all(finished):
                    print('All three evaluations summarized.',flush=True)
                    return
            except subprocess.TimeoutExpired as exc:
                print('Transient scheduler timeout',exc.cmd,flush=True)
            time.sleep(45)
        print('Observer time window ended.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--apply',action='store_true')
    main(parser.parse_args().apply)
