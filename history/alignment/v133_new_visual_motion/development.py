"""Score the clean-trained policy on the already fixed development protocol."""

from argparse import ArgumentParser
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
from v125_plus_glass_replay.production_renderer import CONTRACT, checked as renderer_checked
from v129_motion_correspondence import development as native10k

from .production import ASSETS, BASE, EVAL_BYTES, LAST, OUT as TRAIN, checked as fit_plan, read


OUT=BASE/'development'
PLAN=OUT/'plan.json'
ARM='visual_motion_alignment'
ASSET_ROOT=ASSETS/'evaluation'


def freeze(job):
    p=fit_plan();manifest,protocol=reference.checked()
    assert manifest['case_ids']==p['cases'] and protocol['identity_sha256']==p['protocol']
    assert observe(job)==('COMPLETED','0:0')
    path=TRAIN/f'GPU_{job}/completed.json';r=read(path)
    assert r['status']=='full_clean_motion_alignment_complete' and r['plan_sha256']==p['identity_sha256']
    assert r['new_updates']==5000 and r['coverage']['unique_episodes']==308 and not r['Plus_data_used']
    assert r['coverage']['split']=='train' and r['new_rollouts']==0 and not r['teacher_or_aux_in_policy']
    assert sha(path.with_name('updates.jsonl'))==r['updates_sha256']
    assert [point['step'] for point in r['checkpoints']]==[7500,LAST] and r['selected']==r['checkpoints'][-1]
    option=r['selected']
    assert option['full_restore_exact'] and sha(option['receipt']['path'])==option['receipt']['sha256']
    assert sha(option['auxiliary'])==option['auxiliary_sha256'] and sha(option['validation'])==option['validation_sha256']
    files=(Path(__file__),BASE/'DEVELOPMENT_GPU.sbatch',path,CONTRACT,reference.MANIFEST,ROOT/'alignment/cosmos_eval_shard.py')
    record=dict(utc=now(),cases=p['cases'],protocol=p['protocol'],training_plan=p['identity_sha256'],point=option,
                control_10k=p['control_10000']['receipt']['sha256'],clean_fixture=manifest['fixtures']['clean_t00_i07'],
                renderer=renderer_checked(CONTRACT)['identity_sha256'],sources={str(f):sha(f) for f in files})
    record['identity_sha256']=digest(record);write(PLAN,record)


def checked():
    p=read(PLAN);_,protocol=reference.checked()
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(f)==v for f,v in p['sources'].items())
    assert p['cases']==[x['case_id'] for x in protocol['cases']] and p['protocol']==protocol['identity_sha256']
    return p,protocol


def proof(shard):
    return OUT/f'verified_shard{shard}.json'


def location(shard,job):
    return OUT/f'shard{shard}/GPU_{job}'


def score(shard):
    import traceback
    import numpy as np
    import torch

    from v33.common import allocation
    from v34.evaluate_repair import install
    from v34.evaluation_claim import claim
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v94_parallel_predictive_evaluation.reset_probe import run as reset_probe
    from v110_key_selected_evaluation.policy import Policy
    from v121_adapter_interpolation.evaluate_gpu import fixture_current
    from v124_future_noise_medoid.screen import action_sha, checked as base_plan, restore
    from v125_plus_glass_replay.production_renderer import score_cases

    device=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p,protocol=checked()
    if shard:
        assert read(proof(0))['eval_plan_sha256']==p['identity_sha256']
    job=os.environ['SLURM_JOB_ID'];out=location(shard,job)
    point=p['point'];model=dict(arm=ARM,step=LAST,sha256=point['receipt']['sha256'])
    with claim(OUT,ARM,shard):
        out.mkdir(parents=True)
        state=dict(status='running',phase='reset',job=job,node=device['NodeList'],model=model,results=[],eval_plan_sha256=p['identity_sha256'])
        write(out/'status.json',state)
        try:
            state['reset']=reset_probe(out/'reset',protocol)
            state['phase']='restore'
            runtime=restore(out/'runtime',base_plan())
            fixture=p['clean_fixture'];current=fixture_current(fixture);seed=fixture['video_seed']
            assert action_sha(runtime.predict_action(current,seed))==fixture['expected_action_sha256']
            payload=load(point['receipt'],runtime,fit_plan())
            assert payload['step']==LAST and fingerprint(runtime.model)==point['fingerprint']
            del payload
            before=runtime.predict_action(current,seed)
            assert runtime.model.action_model.routing_trace==list(range(8))*4
            assert runtime.teacher is None and not hasattr(runtime.model,'motion_head')
            runtime.model.requires_grad_(False)
            assert np.array_equal(before,runtime.predict_action(current,seed))
            policy=Policy(runtime,ARM);install()
            from isolated_render import test_ipc_equivalence

            (out/'IPC').mkdir()
            state['IPC']=test_ipc_equivalence(policy,out/'IPC')
            state['fingerprint']=point['fingerprint']
            policy.reset();policy.latencies.clear()
            ASSET_ROOT.mkdir(parents=True,exist_ok=True)
            budget=Budget(OUT,ASSET_ROOT,limit=EVAL_BYTES,per_case=reference.CASE_LIMIT,max_active=1)
            score_cases(policy,reference.cases_for_shard(protocol,shard),model,protocol,out,ASSET_ROOT,budget,state,contract=CONTRACT)
            state['status']='completed'
        except BaseException:
            state.update(status='infrastructure_error',error=traceback.format_exc(),no_outcome_imputed=True)
            raise
        finally:
            write(out/'status.json',state)


def audit(shard,job,p,protocol):
    directory=location(shard,job);s=read(directory/'status.json')
    assert s['status']=='completed' and s['eval_plan_sha256']==p['identity_sha256']
    assert s['reset']['all_four_exact'] and s['IPC']['bitwise_equal_physical_actions'] and s['fingerprint']==p['point']['fingerprint']
    if shard:
        assert read(directory/'renderer/glass_renderer_contract.json')['identity_sha256']==p['renderer']
    rows=[]
    for case,reported in zip(reference.cases_for_shard(protocol,shard),s['results'],strict=True):
        destination=ASSET_ROOT/'rollouts'/case['suite']/case['case_id']
        row=check_trial(destination,case,s['model'],protocol['identity_sha256'],require_v94_observer=False)
        assert (row['case_id'],row['success'],row['steps'])==(reported['case_id'],reported['success'],reported['steps'])
        assert read(destination/'metadata.json')['eval_plan_sha256']==p['identity_sha256']
        row['source']='v133 fixed direct LIBERO-10 / LIBERO-Plus development'
        rows.append(row)
    assert len(rows)==20
    write(proof(shard),dict(job=job,eval_plan_sha256=p['identity_sha256'],rows=rows))


def summarize(p):
    rows=[]
    for shard in range(7):
        native=read(native10k.proof('matched_native',shard))['rows']
        candidate=read(proof(shard))['rows']
        assert [r['case_id'] for r in native]==[r['case_id'] for r in candidate]
        assert all(r['checkpoint_sha256']==p['control_10k'] and r['protocol_sha256']==p['protocol'] for r in native)
        rows.extend(native+candidate)
    assert len(rows)==len({(r['arm'],r['case_id']) for r in rows})==280
    metrics={}
    for group in ('Clean','OOD','Light Conditions','Background Textures','Sensor Noise'):
        values=[r for r in rows if r['category']==group or (group=='OOD' and r['suite']=='plus')]
        metrics[group]=dict(**paired(values,'matched_native',ARM),
                            successes={a:sum(r['success'] for r in values if r['arm']==a) for a in ('matched_native',ARM)},
                            task_cluster_95pp=cluster_interval(values,'matched_native',ARM))
    write(OUT/'summary.json',dict(utc=now(),eval_plan_sha256=p['identity_sha256'],metrics=metrics,rows=rows))


def dispatch():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT/'dispatch.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out=OUT/'dispatch.json';state=read(out) if out.exists() else dict(jobs={})

        def commit(status):
            state.update(utc=now(),status=status,cpu_job=os.environ['SLURM_JOB_ID']);write(out,state)

        while not PLAN.exists():
            source=TRAIN/'submission.json'
            if not source.exists():
                commit('waiting_for_training_admission');time.sleep(40);continue
            job=read(source)['training_job'];observed=observe(job)
            if observed==('COMPLETED','0:0'):
                freeze(job);break
            if observed[0] not in reference.LIVE:
                state['training_terminal']=list(observed);commit('training_terminal_requires_review');return
            commit('waiting_for_actual_training');time.sleep(40)
        p,protocol=checked()
        for shard in range(7):
            while not proof(shard).exists():
                key=str(shard)
                prior=state['jobs'].get(key)
                if prior:
                    observed=observe(prior)
                    if observed==('COMPLETED','0:0'):
                        audit(shard,prior,p,protocol);commit('independently_verified_shard');break
                    if observed[0] not in reference.LIVE:
                        state['eval_terminal']=list(observed);commit('evaluation_terminal_requires_review');return
                else:
                    found=submit(['--time-min=00:35:00','--nodelist='+NODES[0],str(BASE/'DEVELOPMENT_GPU.sbatch'),key])
                    if found:
                        state['jobs'][key]=found;commit('submitted_candidate_shard')
                time.sleep(30)
        while not all(native10k.proof('matched_native',x).exists() for x in range(7)):
            commit('candidate_complete_waiting_for_identical_native_10k_cases');time.sleep(45)
        summarize(p);commit('both_fixed_endpoints_independently_verified')


if __name__=='__main__':
    cli=ArgumentParser();cli.add_argument('--shard',type=int,choices=range(7))
    args=cli.parse_args()
    dispatch() if args.shard is None else score(args.shard)
