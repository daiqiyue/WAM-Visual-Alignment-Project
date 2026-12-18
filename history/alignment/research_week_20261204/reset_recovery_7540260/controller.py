"""Keep the strict renderer guard. Recover only unscored pre-policy RGB failures."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
WEEK=HERE.parent
sys.path.insert(0,str(WEEK))
from evaluation_placement import inspect,slots
from teacher_mean_alignment import development

STUDY=development.BASE
GPU=WEEK/'renderer_recovery_7537568/GPU.sbatch'
CATALOG=json.loads((WEEK/'qualified_development_nodes.json').read_bytes())
REAL_RUN=subprocess.run
ARM=sys.argv[1]
assert ARM in development.ARMS
DEV=STUDY/'evaluations'/ARM/'development'
CPU=os.environ['SLURM_JOB_ID']
assert not os.environ.get('CUDA_VISIBLE_DEVICES') and CPU.isdecimal()


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def accounting(job):
    return subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode,ElapsedRaw'],text=True).strip()


def atomic(path,data):
    temp=path.with_name(path.name+'.reset-recovery.tmp')
    with temp.open('x') as f:json.dump(data,f,indent=2)
    temp.replace(path)


def certified_prefix(plan,shard):
    assert {p.name for p in DEV.glob('verified_shard*.json')}=={f'verified_shard{i}.json' for i in range(shard)}
    certified=[]
    for i in range(shard):
        proof=read(DEV/f'verified_shard{i}.json')
        assert proof['eval_plan_sha256']==plan['identity_sha256']
        certified.extend(r['case_id'] for r in proof['rows'])
    assert certified==plan['cases'][:shard*20]
    budget=read(DEV/'budget.json') if (DEV/'budget.json').exists() else {'active':{},'history':[]}
    assert not budget['active'] and [r['key'] for r in budget['history']]==certified
    rollouts=development.ASSETS/'evaluation'/ARM/'rollouts'
    assert sorted(p.name for p in rollouts.glob('*/*') if p.is_dir())==sorted(certified)


def archive_reset():
    statefile=DEV/'dispatch.json'
    if not statefile.is_file() or read(statefile)['status']!='evaluation_terminal_requires_review':return False
    with (DEV/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        d=read(statefile);plan=read(DEV/'plan.json')
        assert d['status']=='evaluation_terminal_requires_review' and d['eval_terminal']==['FAILED','1:0']
        shard=max(map(int,d['jobs']))
        job=d['jobs'][str(shard)]
        assert d['cpu_job']==CPU or (ARM=='mean_none' and (d['cpu_job'],job)==('7538868','7540260') and '7538868|FAILED|1:0|' in accounting('7538868'))
        info=accounting(job);assert info.startswith(job+'|FAILED|1:0|')
        folder=DEV/f'shard{shard}'/('GPU_'+job)
        status=read(folder/'status.json');guard=read(folder/'reset/progress.json')
        assert status['phase']=='reset' and status['status']=='infrastructure_error' and status['job']==job
        assert status['results']==[] and status['no_outcome_imputed'] and 'Canonical renderer reset mismatch' in status['error']
        assert status['eval_plan_sha256']==plan['identity_sha256'] and not (folder/'runtime').exists()
        assert not (DEV/'evaluation_claims'/ARM/f'shard{shard}').exists()
        assert guard['policy_actions']==0 and guard['rows'] and not guard['rows'][-1]['passed']
        fields=guard['rows'][-1]['fields_exact']
        assert set(fields)=={'image_sha256','wrist_sha256','instruction','proprio_sha256','post_warmup_simulator_state_sha256'}
        assert all(fields[k] for k in ('instruction','proprio_sha256','post_warmup_simulator_state_sha256'))
        assert not (fields['image_sha256'] and fields['wrist_sha256'])
        certified_prefix(plan,shard)
        archive=HERE/(ARM+'_failed_'+job);archive.mkdir(exist_ok=True)
        cap=DEV/f'capacity_before_shard{shard}.json'
        audit=[statefile,folder/'status.json',folder/'reset/progress.json',folder/'reset/binding/EGL_CUDA_binding.json',STUDY/f'eval-{job}.log']
        if (DEV/'budget.json').exists():audit.append(DEV/'budget.json')
        for path in audit:
            target=archive/path.name
            if target.exists():assert sha(target)==sha(path)
            else:shutil.copy2(path,target)
        if cap.exists():
            assert read(cap)['hard_cap']==400000000000 and not (archive/cap.name).exists()
            cap.rename(archive/cap.name)
        assert (archive/cap.name).is_file()
        record=dict(arm=ARM,shard=shard,job=job,node=status['node'],allocated_device=read(archive/'EGL_CUDA_binding.json')['SLURM_JOB_GPUS'],
                    accounting=info,results=0,policy_actions=0,verified_prefix_count=shard*20,plan=plan['identity_sha256'],
                    archived_sources={p.name:sha(p) for p in archive.iterdir() if p.name!='recovery.json'})
        atomic(archive/'recovery.json',record)
        del d['jobs'][str(shard)];d.pop('eval_terminal')
        d.update(cpu_job=CPU,status='reviewed_zero_policy_RGB_reset_failure')
        atomic(statefile,d)
        print('Preserved failed reset',job,'with',shard*20,'verified earlier cases',flush=True)
    return True


def submit(command,*args,**kwargs):
    if not isinstance(command,list) or command[:2]!=['sbatch','--parsable']:return REAL_RUN(command,*args,**kwargs)
    assert command[-3]==str(STUDY/'EVAL_GPU.sbatch') and command[-2]==ARM and command[-1] in list('0123456')
    shard=command[-1];plan=read(DEV/'plan.json')
    assert plan['renderer']==CATALOG['renderer_sha256'] and plan['protocol']==CATALOG['protocol_sha256']
    partition=next(x.split('=')[1] for x in command if x.startswith('--partition='))
    # Node exclusion concerns reset fidelity only and is local to this recovery.
    excluded={'compute-node'}
    for f in HERE.glob('*_failed_*/recovery.json'):
        excluded.add(read(f)['node'])
    preferred={'compute-node','compute-node','compute-node'}
    choices=[]
    for name,entry in CATALOG['verified_by_shard'][shard].items():
        if name in excluded:continue
        node,_=inspect('node',name)
        if not node or partition not in node['Partitions'].split(','):continue
        if not node['State'].startswith(('MIXED','IDLE','ALLOCATED')) or 'DRAIN' in node['State']:continue
        available=slots(node)
        choices.append((available>0,name in preferred,available,name,entry))
    if not choices:
        return subprocess.CompletedProcess(command,1,stdout='',stderr='No alternate verified renderer node available for this partition')
    _,_,_,name,entry=max(choices,key=lambda x:x[:4])
    assert all(sha(Path(p))==h for p,h in entry['sources'].items())
    proof=read(Path(entry['proof']))
    assert proof['job']==entry['job'] and [r['case_id'] for r in proof['rows']]==plan['cases'][20*int(shard):20*(int(shard)+1)]
    assert all(r['protocol_sha256']==plan['protocol'] for r in proof['rows'])
    placed=[('--nodelist='+name) if x.startswith('--nodelist=') else x for x in command]
    placed[-3]=str(GPU)
    result=REAL_RUN(placed,*args,**kwargs)
    with (HERE/(ARM+'_submissions.jsonl')).open('a') as f:
        f.write(json.dumps(dict(cpu=CPU,command=placed,proof=entry['job'],returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))+'\n')
    return result


if __name__=='__main__':
    for line in (HERE/'locked.sha256').read_text().splitlines():
        expected,path=line.split(maxsplit=1)
        assert sha(Path(path))==expected,path
    with (HERE/(ARM+'.lock')).open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        archive_reset()
        with patch.object(subprocess,'run',submit):
            while True:
                try:
                    development.execute(ARM,None)
                except AssertionError:
                    if archive_reset():continue
                    raise
                break
