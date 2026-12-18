"""Evaluate both retained branches on fixed clean and Plus cases."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
import os
from pathlib import Path
import time

from v33.common import ROOT, digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial, paired
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v112_fresh_head_evaluation.budget import Budget
from v121_adapter_interpolation import evaluation as reference
from v122_effective_video_merge.recover_interpolated import NODES

from .production import ARMS, BASE, TRAIN, asset_root, checked as trained, read


EVAL = BASE/'development'
PLAN = EVAL/'plan.json'


def freeze():
    training=trained()
    original,protocol=reference.checked()
    assert training['eval']['protocol_sha256']==protocol['identity_sha256']
    assert training['eval']['ordered_case_ids']==original['case_ids']
    arms={}
    for arm in ARMS:
        file=TRAIN/f'{arm}_verified.json'
        record=read(file)
        assert record['arm']==arm and record['plan_sha256']==training['identity_sha256']
        assert sha(record['result'])==record['result_sha256'] and record['train_updates']==5000
        selected=record['selected']
        assert selected['step'] in training['save_steps'] and selected['optimizer_RNG_restore_exact']
        assert sha(selected['receipt']['path'])==selected['receipt']['sha256']
        arms[arm]=dict(record=str(file),record_sha256=sha(file),selected=selected)
    p=dict(utc=now(),training_sha256=training['identity_sha256'],protocol_sha256=protocol['identity_sha256'],
          arms=arms,fixtures=original['fixtures'],cases=original['case_ids'],reference_manifest_sha256=sha(reference.MANIFEST),
          evaluation_sources={str(path):sha(path) for path in
                              (BASE/'development.py',BASE/'DEVELOPMENT_GPU.sbatch',ROOT/'alignment/cosmos_eval_shard.py')})
    p['identity_sha256']=digest(p)
    write(PLAN,p)
    return p


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(name)==value for name,value in p['evaluation_sources'].items())
    _,protocol=reference.checked()
    assert p['reference_manifest_sha256']==sha(reference.MANIFEST)
    assert p['training_sha256']==trained()['identity_sha256'] and p['protocol_sha256']==protocol['identity_sha256']
    assert p['cases']==[c['case_id'] for c in protocol['cases']]
    return p,protocol


def trial_dir(arm,case):
    return asset_root(arm)/'evaluation'/'rollouts'/case['suite']/case['case_id']


def location(arm,shard,job):
    return EVAL/arm/f'shard{shard}'/f'GPU_{job}'


def proof(arm,shard):
    return EVAL/arm/f'verified_shard{shard}.json'


def evaluate(arm,shard):
    import random
    import traceback

    import numpy as np
    import torch

    from cosmos_eval_shard import score_cases
    from v33.common import allocation
    from v33.evaluate import array_hash
    from v34.evaluate_repair import install as install_ipc
    from v34.evaluation_claim import claim
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v94_parallel_predictive_evaluation.reset_probe import run as reset_probe
    from v110_key_selected_evaluation.policy import Policy
    from v121_adapter_interpolation.evaluate_gpu import fixture_current
    from v121_adapter_interpolation.screen import Runtime, checked as native_endpoints, install, parameters

    device=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p,protocol=checked()
    if shard:
        assert read(proof(arm,0))['eval_plan_sha256']==p['identity_sha256']
    chosen=p['arms'][arm]['selected']
    model=dict(arm=arm,step=chosen['step'],sha256=chosen['receipt']['sha256'])
    job=os.environ['SLURM_JOB_ID']
    out=location(arm,shard,job)
    with claim(EVAL,arm,shard):
        out.mkdir(parents=True)
        status=dict(status='running',phase='renderer',job=job,node=device['NodeList'],results=[],
                    eval_plan_sha256=p['identity_sha256'],model=model)
        write(out/'status.json',status)
        try:
            status['renderer']=reset_probe(out/'reset',protocol)
            status['phase']='restore'
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            torch.cuda.manual_seed_all(0)
            rt=Runtime(out/'runtime','spatial',inference=True)
            source=native_endpoints()
            assert rt.teacher is None and fingerprint(rt.model)==source['initial_trainable_sha256']
            values,_=parameters(source['endpoints']['native']['checkpoint'],5000)
            install(rt,values,values,0)
            actual={cid:array_hash(rt.predict_action(fixture_current(test),test['video_seed']))
                    for cid,test in p['fixtures'].items()}
            assert all(actual[cid]==test['expected_action_sha256'] for cid,test in p['fixtures'].items())
            receipt=load(chosen['receipt'],rt,trained(),opt=None)
            assert receipt['step']==chosen['step'] and fingerprint(rt.model)==chosen['parameter_sha256']
            del receipt,values
            candidate=p['fixtures']['clean_t00_i07']
            chunk=rt.predict_action(fixture_current(candidate),candidate['video_seed'])
            assert rt.model.action_model.routing_trace==list(range(8))*4
            rt.model.eval().requires_grad_(False)
            assert np.array_equal(chunk,rt.predict_action(fixture_current(candidate),candidate['video_seed']))
            status['restore']=dict(teacher_absent=True,native_reference_draws=actual,action_preview_sha256=array_hash(chunk),
                                   selected_parameter_sha256=chosen['parameter_sha256'])
            policy=Policy(rt,arm)
            install_ipc()
            from isolated_render import test_ipc_equivalence
            (out/'IPC').mkdir()
            status['IPC']=test_ipc_equivalence(policy,out/'IPC')
            policy.latencies.clear()
            policy.reset()
            assert not policy.calls and not rt.reference_cache
            assets=asset_root(arm)/'evaluation'
            assets.mkdir(parents=True,exist_ok=True)
            budget=Budget(EVAL/arm,assets,limit=reference.ARM_LIMIT,per_case=reference.CASE_LIMIT,max_active=1)
            cases=reference.cases_for_shard(protocol,shard)
            score_cases(policy,cases,model,protocol,out,assets,budget,status)
            assert len(status['results'])==20
            status.update(status='completed')
        except BaseException:
            status.update(status='infrastructure_error',error=traceback.format_exc(),no_outcome_imputed=True)
            raise
        finally:
            write(out/'status.json',dict(status,finished_utc=now()))


def audit(arm,shard,job,plan,protocol):
    s=read(location(arm,shard,job)/'status.json')
    ch=plan['arms'][arm]['selected']
    assert s['status']=='completed' and s['eval_plan_sha256']==plan['identity_sha256']
    assert s['job']==job and s['model']==dict(arm=arm,step=ch['step'],sha256=ch['receipt']['sha256'])
    assert s['renderer']['all_four_exact'] and s['IPC']['bitwise_equal_physical_actions']
    assert s['restore']['teacher_absent'] and s['restore']['selected_parameter_sha256']==ch['parameter_sha256']
    assert s['restore']['native_reference_draws']=={k:v['expected_action_sha256'] for k,v in plan['fixtures'].items()}
    native=read(reference.BASE/'native_reference_equivalence.json')
    rows=reference.historical_rows(native)
    left=dict(arm='none',step=5000,sha256=native['old_5k'])
    cases=reference.cases_for_shard(protocol,shard)
    assert [r['case_id'] for r in s['results']]==[c['case_id'] for c in cases]
    verified=[]
    for case,result in zip(cases,s['results'],strict=True):
        dest=trial_dir(arm,case)
        new=check_trial(dest,case,s['model'],protocol['identity_sha256'],require_v94_observer=False)
        assert new['success']==result['success'] and new['steps']==result['steps']
        assert read(dest/'metadata.json')['eval_plan_sha256']==plan['identity_sha256']
        old=rows[case['case_id']]
        comparison=check_trial(Path(old['metadata']).parent,case,left,native['old_protocol_sha256'],require_v94_observer=False)
        assert all(str(comparison[k])==old[k] for k in ('success','steps','metadata_sha256','executed_action_array_sha256'))
        verified.extend((new,comparison))
    assert len(verified)==40
    write(proof(arm,shard),dict(utc=now(),eval_plan_sha256=plan['identity_sha256'],job=job,rows=verified))


def summary(arm,p):
    evidence=[read(proof(arm,i)) for i in range(7)]
    assert all(x['eval_plan_sha256']==p['identity_sha256'] for x in evidence)
    rows=[row for packet in evidence for row in packet['rows']]
    assert len(rows)==len({(r['arm'],r['case_id']) for r in rows})==280
    tables={}
    for category in ('Clean','OOD','Light Conditions','Background Textures','Sensor Noise'):
        subset=[r for r in rows if r['category']==category or (category=='OOD' and r['suite']=='plus')]
        tables[category]=dict(**paired(subset,'none',arm),successes=Counter(r['arm'] for r in subset if r['success']),
                              task_cluster_95pp=cluster_interval(subset,'none',arm))
    write(EVAL/arm/'summary.json',dict(utc=now(),eval_plan_sha256=p['identity_sha256'],metrics=tables,rows=rows))


def failed_renderer(arm,shard,job):
    out=location(arm,shard,job)
    if not (out/'status.json').is_file():
        return None
    status=read(out/'status.json')
    if (status['phase']!='renderer' or not status.get('no_outcome_imputed') or status['results']
            or 'Canonical renderer reset mismatch' not in status.get('error','')):
        return None
    _,protocol=checked()
    reset=read(out/'reset/progress.json')
    assert reset['policy_actions']==0 and not reset['rows'][-1]['passed']
    assert all(not trial_dir(arm,c).exists() for c in reference.cases_for_shard(protocol,shard))
    return dict(zero_actions=True,status_sha256=sha(out/'status.json'))


def dispatch():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    EVAL.mkdir(exist_ok=True)
    file=EVAL/'dispatch.json'
    with (EVAL/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=read(file) if file.is_file() else dict(jobs=[])

        def save(status):
            state.update(utc=now(),status=status,CPU_job=os.environ['SLURM_JOB_ID'])
            write(file,state)

        until=time.monotonic()+51_000
        while time.monotonic()<until:
            if not PLAN.is_file():
                if not all((TRAIN/f'{a}_verified.json').is_file() for a in ARMS):
                    save('waiting_verified_retained_training')
                    time.sleep(30)
                    continue
                freeze()
            p,protocol=checked()
            for arm in ARMS:
                missing=[s for s in range(7) if not proof(arm,s).is_file()]
                if not missing:
                    if not (EVAL/arm/'summary.json').is_file():
                        summary(arm,p)
                    continue
                shard=missing[0]
                tried=[j for j in state['jobs'] if (j['arm'],j['shard'])==(arm,shard)]
                last=tried[-1] if tried else None
                if last and not last.get('renderer_failure'):
                    slurm,code=observe(last['job'])
                    last.update(slurm_state=slurm,exit_code=code)
                    if (slurm,code)==('COMPLETED','0:0'):
                        audit(arm,shard,last['job'],p,protocol)
                        save('shard_independently_verified')
                        continue
                    if slurm in reference.LIVE:
                        continue
                    evidence=failed_renderer(arm,shard,last['job'])
                    if not evidence:
                        last['needs_review']=True
                        continue
                    last['renderer_failure']=evidence
                    save('zero_action_attempt_preserved')
                nodes=[node for node in NODES if node not in {r['node'] for r in tried}]
                if not nodes:
                    continue
                timing=['--time-min=00:35:00'] if shard==0 else []
                node=nodes[0]
                job=submit([*timing,'--nodelist='+node,str(BASE/'DEVELOPMENT_GPU.sbatch'),arm,str(shard)])
                if job:
                    state['jobs'].append(dict(arm=arm,shard=shard,job=job,node=node))
                    save('fixed_evaluation_shard_submitted')
            if all((EVAL/a/'summary.json').is_file() for a in ARMS):
                save('complete_all_fixed_development_trials')
                return
            save('watching_fixed_development_trials')
            time.sleep(30)
        save('controller_ending_keep_jobs')


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--arm',choices=ARMS)
    parser.add_argument('--shard',type=int,choices=range(7))
    args=parser.parse_args()
    dispatch() if args.arm is None else evaluate(args.arm,args.shard)
