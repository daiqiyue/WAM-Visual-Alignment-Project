"""Evaluate the qualified inference rule on the unchanged clean/Plus manifest."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import time

from v33.common import ROOT, SHARED, digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial, paired, read
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import Budget, used_bytes
from v121_adapter_interpolation import evaluation as reference
from v122_effective_video_merge.recover_interpolated import NODES

from .consensus import DRAW_OFFSETS, choose
from .screen import BASE, PLAN as SCREEN, action_sha, checked as screen_checked, restore


ARM = 'future_noise_medoid'
EVAL = BASE/'development'
PLAN = EVAL/'plan.json'
ASSETS = SHARED/'assets/cosmos_visual_alignment/v124_future_noise_medoid'
LIMIT = 475_000_000


class ConsensusRuntime:
    def __init__(self,base):
        self.base=base
        self.events=[]

    def __getattr__(self,name):
        return getattr(self.base,name)

    def predict_action(self,current,seed):
        blocks,times=self.base.draws(current,seed)
        index,chosen,scores=choose(blocks,self.base.adapter.stats)
        self.events.append(dict(seeds=[seed+k for k in DRAW_OFFSETS],action_seed=seed+1,chosen=index,
                                action_hashes=[action_sha(a) for a in blocks],costs=scores.tolist(),seconds=times))
        return chosen


def admit():
    from v123_action_protected_alignment.production import measure

    job=read(BASE/'submission.json')['GPU_job']
    assert observe(job)==('COMPLETED','0:0')
    file=BASE/f'GPU_{job}'/'completed.json'
    report=read(file)
    fixed=screen_checked()
    assert report['plan_sha256']==fixed['identity_sha256'] and report['clean_eligible']
    assert report['parameter_sha_unchanged'] and report['new_optimizer_updates']==0
    assert len(report['rows'])==142 and len({r['episode_index'] for r in report['rows']})==71
    prior,protocol=reference.checked()
    assert prior['historical_native_sha256']==fixed['checkpoint_sha256']
    with storage_snapshot_lock():
        old=measure()
        total=old['projected_bytes']+max(0,LIMIT-used_bytes(ASSETS))
        capacity=dict(utc=now(),previous=old,projected_bytes=total,limit=reference.CAP,passed=total<=reference.CAP)
        write(EVAL/'capacity.json',capacity)
    if not capacity['passed']:
        return False
    policy=dict(screen_sha256=sha(file),native_5k_sha256=fixed['checkpoint_sha256'],draw_offsets=list(DRAW_OFFSETS),
                action_chunk_rule=fixed['policy'])
    p=dict(utc=now(),protocol_sha256=protocol['identity_sha256'],cases=prior['case_ids'],fixtures=prior['fixtures'],
           prior_manifest_sha256=sha(reference.MANIFEST),screen_plan_sha256=sha(SCREEN),screen_path=str(file),
           policy=policy,policy_sha256=digest(policy),capacity=capacity,
           sources={str(f):sha(f) for f in (BASE/'development.py',BASE/'DEVELOPMENT_GPU.sbatch',
                                            ROOT/'alignment/cosmos_eval_shard.py')})
    p['identity_sha256']=digest(p)
    write(PLAN,p)
    return True


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['policy_sha256']==digest(p['policy'])
    assert sha(SCREEN)==p['screen_plan_sha256'] and sha(p['screen_path'])==p['policy']['screen_sha256']
    assert sha(reference.MANIFEST)==p['prior_manifest_sha256'] and p['capacity']['passed']
    assert all(sha(f)==value for f,value in p['sources'].items())
    _,protocol=reference.checked()
    assert p['protocol_sha256']==protocol['identity_sha256'] and p['cases']==[c['case_id'] for c in protocol['cases']]
    return p,protocol


def verified(shard):
    return EVAL/f'verified_shard{shard}.json'


def location(shard,job):
    return EVAL/f'shard{shard}'/f'GPU_{job}'


def case_dir(case):
    return ASSETS/'rollouts'/case['suite']/case['case_id']


def evaluate(shard):
    import traceback

    import numpy as np
    import torch

    from cosmos_eval_shard import score_cases
    from v33.common import allocation
    from v34.evaluate_repair import install as install_ipc
    from v34.evaluation_claim import claim
    from v94_parallel_predictive_evaluation.reset_probe import run as reset_probe
    from v110_key_selected_evaluation.policy import Policy
    from v121_adapter_interpolation.evaluate_gpu import fixture_current

    dev=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p,protocol=checked()
    if shard:
        assert read(verified(0))['eval_plan_sha256']==p['identity_sha256']
    job=os.environ['SLURM_JOB_ID']
    out=location(shard,job)
    model=dict(arm=ARM,step=5000,sha256=p['policy_sha256'])
    with claim(EVAL,ARM,shard):
        out.mkdir(parents=True)
        s=dict(status='running',phase='renderer',job=job,node=dev['NodeList'],results=[],model=model,
               eval_plan_sha256=p['identity_sha256'])
        write(out/'status.json',s)
        try:
            s['renderer']=reset_probe(out/'reset',protocol)
            s['phase']='restore'
            base=restore(out/'runtime',screen_checked())
            replay={cid:action_sha(base.predict_action(fixture_current(f),f['video_seed'])) for cid,f in p['fixtures'].items()}
            assert replay=={cid:f['expected_action_sha256'] for cid,f in p['fixtures'].items()}
            assert base.teacher is None
            base.model.eval().requires_grad_(False)
            rt=ConsensusRuntime(base)
            sample=p['fixtures']['clean_t00_i07']
            current=fixture_current(sample)
            assert np.array_equal(rt.predict_action(current,7),rt.predict_action(current,7))
            s['restore']=dict(replay=replay,teacher_absent=True,alternate_video_offsets=list(DRAW_OFFSETS))
            policy=Policy(rt,ARM)
            install_ipc()
            from isolated_render import test_ipc_equivalence
            (out/'IPC').mkdir()
            s['IPC']=test_ipc_equivalence(policy,out/'IPC')
            rt.events.clear()
            policy.latencies.clear()
            policy.reset()
            assert not rt.reference_cache and not policy.calls

            def save_draws(dst,result):
                assert len(rt.events)==(result['steps']+7)//8
                write(dst/'video_draws.json',rt.events)
                rt.events.clear()

            ASSETS.mkdir(parents=True,exist_ok=True)
            budget=Budget(EVAL,ASSETS,limit=LIMIT,per_case=reference.CASE_LIMIT,max_active=1)
            score_cases(policy,reference.cases_for_shard(protocol,shard),model,protocol,out,ASSETS,budget,s,save_draws)
            assert len(s['results'])==20
            s['status']='completed'
        except BaseException:
            s.update(status='infrastructure_error',error=traceback.format_exc(),no_outcome_imputed=True)
            raise
        finally:
            write(out/'status.json',dict(s,finished_utc=now()))


def audit(shard,job,p,protocol):
    s=read(location(shard,job)/'status.json')
    assert s['status']=='completed' and s['eval_plan_sha256']==p['identity_sha256'] and s['job']==job
    assert s['renderer']['all_four_exact'] and s['IPC']['bitwise_equal_physical_actions'] and s['restore']['teacher_absent']
    assert s['restore']['replay']=={cid:f['expected_action_sha256'] for cid,f in p['fixtures'].items()}
    assert s['model']==dict(arm=ARM,step=5000,sha256=p['policy_sha256'])
    native=read(reference.BASE/'native_reference_equivalence.json')
    originals=reference.historical_rows(native)
    old_model=dict(arm='none',step=5000,sha256=native['old_5k'])
    cases=reference.cases_for_shard(protocol,shard)
    assert [r['case_id'] for r in s['results']]==[c['case_id'] for c in cases]
    rows=[]
    for case,result in zip(cases,s['results'],strict=True):
        dst=case_dir(case)
        current=check_trial(dst,case,s['model'],protocol['identity_sha256'],require_v94_observer=False)
        assert current['steps']==result['steps'] and current['success']==result['success']
        assert read(dst/'metadata.json')['eval_plan_sha256']==p['identity_sha256']
        draws=read(dst/'video_draws.json')
        trace=[json.loads(x) for x in (dst/'action_trace.jsonl').read_text().splitlines()]
        for i,(d,t) in enumerate(zip(draws,trace,strict=True)):
            assert d['action_seed']==t['action_seed']==8+i and d['seeds']==[7+i+k for k in DRAW_OFFSETS]
            assert d['chosen']==min(range(3),key=lambda j:d['costs'][j])
            assert d['action_hashes'][d['chosen']]==t['action_sha256']
        old=originals[case['case_id']]
        baseline=check_trial(Path(old['metadata']).parent,case,old_model,native['old_protocol_sha256'],require_v94_observer=False)
        assert all(str(baseline[k])==old[k] for k in ('success','steps','metadata_sha256','executed_action_array_sha256'))
        rows.extend((dict(current,selected_alternate_draws=sum(d['chosen']>0 for d in draws)),baseline))
    assert len(rows)==40
    write(verified(shard),dict(utc=now(),eval_plan_sha256=p['identity_sha256'],job=job,rows=rows))


def report(p):
    records=[read(verified(shard)) for shard in range(7)]
    assert all(r['eval_plan_sha256']==p['identity_sha256'] for r in records)
    rows=[row for r in records for row in r['rows']]
    assert len(rows)==len({(r['arm'],r['case_id']) for r in rows})==280
    metrics={}
    for category in ('Clean','OOD','Light Conditions','Background Textures','Sensor Noise'):
        data=[r for r in rows if r['category']==category or (category=='OOD' and r['suite']=='plus')]
        metrics[category]=dict(**paired(data,'none',ARM),successes=Counter(r['arm'] for r in data if r['success']),
                               task_cluster_95pp=cluster_interval(data,'none',ARM))
    write(EVAL/'summary.json',dict(utc=now(),eval_plan_sha256=p['identity_sha256'],metrics=metrics,rows=rows))


def dispatch():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    EVAL.mkdir(exist_ok=True)
    path=EVAL/'dispatch.json'
    with (EVAL/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        d=read(path) if path.is_file() else dict(jobs=[])

        def commit(status):
            d.update(utc=now(),status=status,CPU_job=os.environ['SLURM_JOB_ID'])
            write(path,d)

        if not PLAN.is_file():
            commit('measuring_storage_and_verifying_clean_screen')
            if not admit():
                commit('persistent_space_not_admitted')
                return
        p,protocol=checked()
        end=time.monotonic()+51_000
        while time.monotonic()<end:
            missing=[i for i in range(7) if not verified(i).is_file()]
            if not missing:
                report(p)
                commit('all_140_new_trials_independently_verified')
                return
            shard=missing[0]
            attempts=[a for a in d['jobs'] if a['shard']==shard]
            last=attempts[-1] if attempts else None
            if last and not last.get('renderer_failure'):
                state,code=observe(last['job'])
                last.update(slurm_state=state,exit_code=code)
                if (state,code)==('COMPLETED','0:0'):
                    audit(shard,last['job'],p,protocol)
                    commit('shard_independently_verified')
                    continue
                if state in reference.LIVE:
                    time.sleep(25)
                    continue
                out=location(shard,last['job'])
                st=read(out/'status.json') if (out/'status.json').is_file() else {}
                if not (st.get('phase')=='renderer' and st.get('no_outcome_imputed') and not st.get('results') and
                        'Canonical renderer reset mismatch' in st.get('error','')):
                    commit('terminal_shard_preserved_for_review')
                    return
                reset=read(out/'reset/progress.json')
                assert reset['policy_actions']==0 and not reset['rows'][-1]['passed']
                assert all(not case_dir(c).exists() for c in reference.cases_for_shard(protocol,shard))
                last['renderer_failure']=sha(out/'status.json')
                commit('zero_action_failure_preserved')
            choices=[node for node in NODES if node not in {a['node'] for a in attempts}]
            if not choices:
                commit('rendering_nodes_exhausted')
                return
            job=submit(['--nodelist='+choices[0],str(BASE/'DEVELOPMENT_GPU.sbatch'),str(shard)])
            if job:
                d['jobs'].append(dict(shard=shard,job=job,node=choices[0]))
            commit('waiting_on_fixed_shard' if job else 'waiting_on_slurm_submit_slot')
            time.sleep(25)
        commit('controller_ending_keep_existing_gpu_jobs')


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('--shard',type=int,choices=range(7))
    args=a.parse_args()
    dispatch() if args.shard is None else evaluate(args.shard)
