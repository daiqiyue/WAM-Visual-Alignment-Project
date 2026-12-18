"""Narrow recovery of zero-policy infrastructure failures, preserving all science.

Only the lock namespace maps reference_and_KV to reference_and_kv. Model labels,
checkpoints, protocol, renderer equality, sampling, scorer and metrics stay fixed.
No global source is edited, no active owner is stolen, no policy failure retried.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from unittest.mock import patch
from policy_reference_alignment.common import BASE,ROOT,ASSETS,ARMS,read,write,sha,digest

HERE=Path(__file__).resolve().parent
FAILED={'reference_control':dict(GPU='7291500',CPU='7287410',seconds=563),
        'reference_and_KV':dict(GPU='7291543',CPU='7287411',seconds=231)}
ORIGINAL_GPU=BASE/'EVAL_GPU.sbatch'
ALIASES={'reference_control':'reference_control','reference_and_KV':'reference_and_kv'}


def bound_claim(expected_base):
    from v34.evaluation_claim import claim as original
    @contextmanager
    def guarded(base,arm,shard):
        assert Path(base)==Path(expected_base) and arm in ALIASES and shard in range(7)
        assert not (Path(base)/f'verified_shard{shard}.json').exists(),'Already independently verified'
        for source in (Path(base)/f'shard{shard}').glob('GPU_*/status.json'):
            assert read(source).get('status')!='completed','Preserve completed scoring; audit instead of rerunning'
        # The original atomic owner/history/release behavior is retained.
        with original(base,ALIASES[arm],shard) as owner:yield owner
    return guarded


def cpu_test():
    from v34.evaluation_claim import claim
    with tempfile.TemporaryDirectory(prefix='cosmos_claim_recovery_',dir='/tmp') as temp:
        base=Path(temp)
        try:
            with claim(base,'reference_and_KV',0):pass
        except AssertionError:pass
        else:raise AssertionError('Original capital-label error not reproduced')
        wrapper=bound_claim(base)
        for arm in ARMS:
            with wrapper(base,arm,0) as owner:
                assert owner['arm']==ALIASES[arm]
                try:
                    with wrapper(base,arm,0):pass
                except RuntimeError:pass
                else:raise AssertionError('Concurrent owner was not refused')
            assert not (base/'evaluation_claims'/ALIASES[arm]/'shard0').exists()
        try:
            with wrapper(base,'reference_and_KV/../other',0):pass
        except AssertionError:pass
        else:raise AssertionError('Unsafe label accepted')
        write(base/'verified_shard0.json',dict(completed=True))
        try:
            with wrapper(base,'reference_and_KV',0):pass
        except AssertionError:pass
        else:raise AssertionError('Completed scoring allowed to repeat')
    result=dict(status='completed_CPU_minimal_reproduction_and_recovery',
        utc=datetime.now(timezone.utc).isoformat(),original_capital_label_rejected=True,
        exact_two_label_allowlist=True,atomic_concurrent_owner_refused=True,
        owner_release_preserved=True,unsafe_label_refused=True,completed_shard_refused=True,
        policy_model_label_changed=False,GPU_calls=0,new_rollouts=0,source_sha256=sha(__file__))
    assert not (HERE/'CPU_test.json').exists();write(HERE/'CPU_test.json',result)


def prepare():
    assert not (HERE/'contract.json').exists()
    test=read(HERE/'CPU_test.json');assert test['status'].startswith('completed') and test['source_sha256']==sha(__file__)
    files=[Path(__file__),HERE/'CPU.sbatch',HERE/'GPU.sbatch',HERE/'CPU_test.json',
        ROOT/'alignment/v34/evaluation_claim.py',BASE/'development.py',BASE/'inference_metrics.py',
        BASE/'INFERENCE_METRICS_LOCK.json',BASE/'REPORT_SOURCE_LOCK.json']
    snapshots={};plans={}
    inputs=HERE/'original_failures';inputs.mkdir()
    for arm,item in FAILED.items():
        state=subprocess.check_output(['sacct','-X','-n','-P','-j',item['GPU']+','+item['CPU'],'-o','JobIDRaw,State,ExitCode,ElapsedRaw'],text=True)
        assert all(any(line.startswith(j+'|FAILED|1:0|') for line in state.splitlines()) for j in (item['GPU'],item['CPU']))
        folder=BASE/'evaluations'/arm/'development';plan=read(folder/'plan.json')
        assert all(sha(f)==h for f,h in plan['sources'].items())
        assert not list(folder.glob('verified_shard*.json'))
        prior=read(folder/'dispatch.json');assert prior['jobs']=={'0':item['GPU']} and prior['status']=='evaluation_terminal_requires_review'
        actor_root=ASSETS/'evaluation'/arm
        assert not list(actor_root.rglob('result.json')) and not list(actor_root.rglob('metadata.json'))
        if arm=='reference_control':
            s=read(folder/'shard0'/('GPU_'+item['GPU'])/'status.json')
            assert s['phase']=='reset' and s['results']==[] and s['status']=='infrastructure_error'
            assert 'Canonical renderer reset mismatch' in s['error']
        else:assert not (folder/'shard0'/('GPU_'+item['GPU'])).exists()
        copy=inputs/arm;copy.mkdir()
        paths=[folder/'plan.json',folder/'dispatch.json',BASE/f'eval-{item["GPU"]}.log',BASE/f'development-dispatch-{item["CPU"]}.log']
        if arm=='reference_control':paths.append(folder/'shard0'/('GPU_'+item['GPU'])/'status.json')
        for number,path in enumerate(paths):
            destination=copy/f'{number}_{path.name}';shutil.copyfile(path,destination)
            snapshots[str(path)]=dict(snapshot=str(destination),sha256=sha(path))
            files.append(destination)
        (copy/'sacct_at_preparation.txt').write_text(state)
        files.append(folder/'plan.json');plans[arm]=dict(path=str(folder/'plan.json'),identity_sha256=plan['identity_sha256'],sha256=sha(folder/'plan.json'))
    contract=dict(utc=datetime.now(timezone.utc).isoformat(),reason='Capital KV rejected by old lowercase-only lock; separate control canonical RGB reset mismatch. Both zero policy actions. Root cause of RGB mismatch remains unknown.',
        failed=FAILED,original_plans=plans,snapshots=snapshots,
        original_failed_GPU_seconds=794,claim_aliases=ALIASES,
        change='Exact lock identifier alias only; retain model labels and all original scorer/model/renderer/metrics code. Fresh reset must pass all original exact checks. No renderer threshold/config weakening.',
        model_or_checkpoint_or_case_or_sampling_changed=False,new_scored_cases_added=0,
        sources={str(p.relative_to(ROOT)):sha(p) for p in files})
    contract['identity_sha256']=digest(contract);write(HERE/'contract.json',contract)


def checked():
    p=read(HERE/'contract.json');assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(ROOT/name)==h for name,h in p['sources'].items())
    for arm,entry in p['original_plans'].items():assert sha(entry['path'])==entry['sha256']
    return p


def run(arm,shard):
    p=checked();assert arm in ARMS
    from policy_reference_alignment import development
    if shard is not None:
        from v34 import evaluation_claim
        write(HERE/('GPU_source_'+os.environ['SLURM_JOB_ID']+'.json'),dict(
            recovery_contract=p['identity_sha256'],original_eval_plan=p['original_plans'][arm]['identity_sha256'],
            arm=arm,shard=shard,lock_identifier=ALIASES[arm],model_label_unchanged=True,source_sha256=sha(__file__)))
        with patch.object(evaluation_claim,'claim',bound_claim(BASE/'evaluations'/arm/'development')):
            development.execute(arm,shard)
        return
    out=BASE/'evaluations'/arm/'development'
    with (HERE/(arm+'.controller.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        marker=HERE/(arm+'_handoff.json');assert not marker.exists(),'Review prior recovery; do not blindly clear jobs'
        old=FAILED[arm]
        for job in (old['CPU'],old['GPU']):
            state=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode'],text=True)
            assert job+'|FAILED|1:0' in state
        with (out/'dispatch.lock').open('a') as original_lock:
            fcntl.flock(original_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            prior=read(out/'dispatch.json');assert prior['jobs']=={'0':old['GPU']} and prior['status']=='evaluation_terminal_requires_review'
            assert not list(out.glob('verified_shard*.json'))
            assert not (out/'evaluation_claims'/ALIASES[arm]/'shard0').exists()
            current=dict(prior);current['jobs']={};current.pop('eval_terminal',None)
            current.update(status='reviewed_zero_policy_infrastructure_recovery',prior_failed_job=old['GPU'],
                recovery_contract=p['identity_sha256'],cpu_job=os.environ['SLURM_JOB_ID'])
            write(out/'dispatch.json',current)
            write(marker,dict(original_dispatch=prior,recovery_dispatch=current,contract=p['identity_sha256']))
        real_run=subprocess.run
        def routed(command,*args,**kwargs):
            adapted=command
            if isinstance(command,list) and command and command[0]=='sbatch' and str(ORIGINAL_GPU) in command:
                assert command[-2]==arm and command[-1] in [str(i) for i in range(7)]
                adapted=[str(HERE/'GPU.sbatch') if a==str(ORIGINAL_GPU) else a for a in command]
            result=real_run(adapted,*args,**kwargs)
            if adapted is not command:
                with (HERE/'GPU_submissions.jsonl').open('a',buffering=1) as stream:
                    stream.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),arm=arm,shard=command[-1],
                        returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,
                        original_script=str(ORIGINAL_GPU),actual_script=str(HERE/'GPU.sbatch'),contract=p['identity_sha256']))+'\n')
            return result
        with patch.object(subprocess,'run',routed):development.execute(arm,None)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('test','prepare','dispatch','score'))
    parser.add_argument('--arm',choices=ARMS);parser.add_argument('--shard',type=int,choices=range(7));args=parser.parse_args()
    if args.stage=='test':cpu_test()
    elif args.stage=='prepare':prepare()
    else:
        assert args.arm is not None and ((args.shard is None)==(args.stage=='dispatch'))
        run(args.arm,args.shard)
