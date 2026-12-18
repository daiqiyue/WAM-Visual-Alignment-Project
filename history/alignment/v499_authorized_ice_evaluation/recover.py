"""Replace frozen evaluation jobs held before execution after the ICE pilot passes."""

from argparse import ArgumentParser
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess


HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PROTOCOL=ROOT/'v110_key_selected_evaluation/evaluation_protocol.json'
REGISTRY={
    'stall':dict(folder='v490_closed_stall_noise',shards=('7254268','7254269','7254270','7254271','7254272','7254273'),
                 old_audit='7254274',first=1,plan='plan.json'),
    'path':dict(folder='v494_pregrasp_policy_switch',shards=('7254331',),old_audit='7254332',first=0,
                plan='development/pregrasp_policy_switch/plan.json'),
    'visual_bound':dict(folder='v495_pregrasp_trigger_visual_bound',shards=('7254431','7254433','7254434'),
                        old_audit='7254435',first=0,plan='plan.json'),
    'envelope':dict(folder='v497_early_envelope_policy_switch',shards=('7254490',),old_audit='7254491',first=0,
                    plan='development/early_envelope_policy_switch/plan.json'),
}


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def command(*args):
    return subprocess.check_output(args,text=True).strip()


def submit(*args):
    job=command('sbatch','--parsable',*args)
    assert job.isdecimal()
    return job


def assert_terminal(job,state,code):
    row=command('sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode')
    assert f'{job}|{state}|{code}' in row.splitlines(), row


def identity(packet):
    payload={key:value for key,value in packet.items() if key!='identity_sha256'}
    return sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def verify_stall_shard(job,shard,path,protocol):
    measured=read(path/f'GPU_{job}'/'status.json')
    locked=read(path/'plan.json')
    assert measured['job']==job and measured['status']=='completed' and measured['shard']==shard
    assert measured['eval_plan_sha256']==locked['identity_sha256']==identity(locked)
    assert locked['protocol']==protocol['identity_sha256']==identity(protocol)
    assert locked['cases']==[case['case_id'] for case in protocol['cases']]
    cases=protocol['cases'][20*shard:20*(shard+1)]
    assert len(measured['results'])==len(cases)==20
    assert measured['model']==dict(arm=locked['arm'],step=locked['checkpoint']['step'],
                                   sha256=locked['checkpoint']['receipt']['sha256'])
    for row,case in zip(measured['results'],cases,strict=True):
        cid=case['case_id']
        assert row['case_id']==cid and type(row['success']) is bool and 1<=row['steps']<=locked['horizon']
        folder=path/'rollout_storage/rollouts'/case['suite']/cid
        metadata=read(folder/'metadata.json')
        assert row=={key:metadata[key] for key in ('case_id','steps','success')}
        assert metadata['status']=='completed' and not metadata['exceptions'] and metadata['GPU_job']==job
        assert metadata['suite']==case['suite'] and metadata['task_index']==case['task_index']
        assert metadata['checkpoint_sha256']==measured['model']['sha256']
        assert metadata['eval_plan_sha256']==locked['identity_sha256'] and metadata['protocol_sha256']==locked['protocol']
        assert metadata['reset_and_all_chunk_seeds_verified'] and metadata['replan_steps']==locked['stride']
        reasons=('simulator_success',) if row['success'] else ('520_step_limit','simulator_done')
        assert metadata['termination_reason'] in reasons
        if metadata['termination_reason']=='520_step_limit':
            assert row['steps']==locked['horizon']
        assert read(folder/'raw_initial_state_guard.json')['passed']
        guard=read(folder/'canonical_start_guard.json')
        assert guard['passed'] and sha(case['canonical_start_reference'])==case['canonical_reference_sha256']
        assert guard['actual']==read(case['canonical_start_reference'])
        assert (folder/'actions.npy').stat().st_size>0 and (folder/'simulator_rollout.mp4').stat().st_size>0
    return measured


def verify_pilot(job):
    assert_terminal(job,'COMPLETED','0:0')
    path=ROOT/REGISTRY['stall']['folder']
    result=verify_stall_shard(job,1,path,read(PROTOCOL))
    print('ICE_PILOT_SHARD_VERIFIED',job,len(result['results']),flush=True)


def held(job):
    state=command('squeue','-h','-j',job,'-o','%T %R %P %q')
    assert state=='PENDING (JobHeldUser) ice-gpu coc-ice',(job,state)


def cancel_pending(job):
    live=dict(line.split() for line in command('squeue','-h','-u','researcher','-o','%i %T').splitlines())
    if job in live:
        assert live[job]=='PENDING',(job,live[job])
        command('scancel',job)


def pending_recovery(recovery,pilot):
    submitted=dict(line.split() for line in (HERE/'recovery_submission.tsv').read_text().splitlines())
    assert submitted=={'pilot':pilot,'conditional_recovery':recovery}
    raw=command('scontrol','show','job','-o',recovery)
    fields=dict(item.split('=',1) for item in raw.split() if '=' in item)
    assert fields['JobId']==recovery and fields['JobState']=='PENDING'
    assert (fields['Account'],fields['Partition'],fields['QOS'])==('ece','ice-cpu','coc-ice')
    assert fields['Dependency'].split('(')[0]==f'afterok:{pilot}',fields['Dependency']


def run(pilot,prestage_after=None):
    if prestage_after is None:
        verify_pilot(pilot)
        gated=[]
    else:
        pending_recovery(prestage_after,pilot)
        gated=[f'--dependency=afterok:{prestage_after}']
    path=HERE/'replacement_jobs.tsv'
    reports={}
    with path.open('a+') as journal:
        fcntl.flock(journal,fcntl.LOCK_EX)
        journal.seek(0)
        saved={(name,shard):(old,new) for name,shard,old,new in (line.split() for line in journal if line.strip())}
        assert saved['stall','1']==('7254268',pilot)

        def register(name,shard,old,new):
            journal.write(f'{name}\t{shard}\t{old}\t{new}\n')
            journal.flush()
            saved[name,shard]=(old,new)

        for name,config in REGISTRY.items():
            source=ROOT/config['folder']
            plan=read(source/config['plan'])
            assert all(sha(path)==value for path,value in plan['sources'].items())
            jobs=[]
            for shard,old in enumerate(config['shards'],config['first']):
                key=str(shard)
                if (name,key) not in saved:
                    held(old)
                    replacement=submit(*gated,f'--output={source/"gpu-%j.log"}',str(HERE/'GPU.sbatch'),name,key)
                    register(name,key,old,replacement)
                prior,new=saved[name,key]
                assert prior==old
                if prestage_after is None and old!='7254268':
                    cancel_pending(old)
                jobs.append(new)
            if (name,'audit') not in saved:
                if name in ('path','envelope'):
                    body=[str(HERE/'CONTROL.sbatch'),name,jobs[0]]
                elif name=='stall':
                    body=[str(source/'CPU.sbatch'),'evaluate','audit',*jobs]
                else:
                    body=[str(source/'CPU.sbatch'),*jobs]
                # Some earlier replacements may already have completed when this is retried.
                live=set(command('squeue','-h','-u','researcher','-o','%i').splitlines())
                active=[job for job in jobs if job in live]
                for job in jobs:
                    if job not in live:
                        assert_terminal(job,'COMPLETED','0:0')
                dependency=['--dependency=afterok:'+':'.join(active)] if active else []
                audit=submit('--qos=coc-ice',f'--output={source/"cpu-%j.log"}',*dependency,*body)
                register(name,'audit',config['old_audit'],audit)
            previous,audit=saved[name,'audit']
            assert previous==config['old_audit']
            if prestage_after is None:
                cancel_pending(previous)
            reports[name]=dict(gpu=jobs,audit=audit,original_plan=plan['identity_sha256'])
    tag='ICE_RECOVERY_ACCEPTED' if prestage_after is None else 'ICE_RECOVERY_DEPENDENCIES_ACCEPTED'
    print(tag,json.dumps(reports),flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('pilot')
    cli.add_argument('--prestage-after')
    options=cli.parse_args()
    assert options.pilot.isdecimal() and (options.prestage_after is None or options.prestage_after.isdecimal())
    run(options.pilot,options.prestage_after)
