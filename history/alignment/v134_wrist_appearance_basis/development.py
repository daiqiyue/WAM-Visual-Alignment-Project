"""Direct clean and Plus rollout comparison of the frozen low-rank wrist candidate."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
import os
from pathlib import Path
import time

from v33.common import ROOT, SHARED, digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial, paired
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import Budget, used_bytes
from v121_adapter_interpolation import evaluation as reference
from v122_effective_video_merge.recover_interpolated import NODES
from v125_plus_glass_replay.production_renderer import CONTRACT, checked as renderer_ready
from v133_new_visual_motion.production import capacity as existing_capacity

from .screen import BASE, BOUND, PLAN as CLEAN, read


OUT=BASE/'development'
PLAN=OUT/'plan.json'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v134_wrist_appearance_basis'
ARM='wrist_low_rank'
LIMIT=350_000_000


def total_capacity():
    prior=existing_capacity()
    required=max(0,LIMIT-used_bytes(ASSETS))
    total=prior['projected_bytes']+required
    return dict(utc=now(),prior=prior,requested_remainder=required,projected_bytes=total,admitted=total<=reference.CAP)


def admit():
    verified=BASE/'verified_clean_screen.json';q=read(verified)
    assert q['plan_sha256']==sha(CLEAN) and observe(q['job'])==('COMPLETED','0:0')
    source=BASE/f"GPU_{q['job']}/completed.json"
    assert q['receipt_sha256']==sha(source)
    if not q['qualified_clean']:
        return 'offline_clean_screen_did_not_qualify'
    manifest,protocol=reference.checked()
    assert read(CLEAN)['native']==manifest['historical_native_sha256']
    assert Counter(x['suite'] for x in protocol['cases'])=={'clean':20,'plus':120}
    with storage_snapshot_lock():
        cap=total_capacity();write(OUT/'capacity.json',cap)
        if not cap['admitted']:
            return 'waiting_for_team_capacity'
        files=(Path(__file__),BASE/'DEVELOPMENT_GPU.sbatch',BASE/'EXPORT_GPU.sbatch',BASE/'calibration_export.py',
               BASE/'screen.py',verified,CLEAN,source,CONTRACT,reference.MANIFEST,ROOT/'alignment/cosmos_eval_shard.py')
        p=dict(utc=now(),cases=manifest['case_ids'],protocol=protocol['identity_sha256'],native=read(CLEAN)['native'],
               clean_receipt=str(source),replay_node=read(source)['node'],renderer=renderer_ready(CONTRACT)['identity_sha256'],
               sources={str(x):sha(x) for x in files})
        p['identity_sha256']=digest(p);write(PLAN,p)
    return 'admitted_fixed_cases'


def checked():
    p=read(PLAN);_,protocol=reference.checked()
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(f)==v for f,v in p['sources'].items())
    assert [c['case_id'] for c in protocol['cases']]==p['cases'] and protocol['identity_sha256']==p['protocol']
    return p,protocol


def proof(shard):
    return OUT/f'verified_shard{shard}.json'


def location(shard,job):
    return OUT/f'shard{shard}/GPU_{job}'


def exported(job,p):
    path=OUT/f'export_{job}/completed.json';r=read(path)
    assert r['job']==job and r['eval_plan_sha256']==p['identity_sha256']
    assert r['status']=='verified_clean_fit_replayed_frozen' and r['clean_only'] and r['matched_validation_windows']==142
    assert sha(p['clean_receipt'])==r['qualified_clean_receipt_sha256'] and sha(r['path'])==r['sha256']
    return r


def score(shard):
    import traceback
    import torch

    from v33.common import allocation
    from v34.evaluate_repair import install
    from v34.evaluation_claim import claim
    from v94_parallel_predictive_evaluation.reset_probe import run as reset_probe
    from v110_key_selected_evaluation.policy import Policy
    from v121_adapter_interpolation.evaluate_gpu import fixture_current
    from v124_future_noise_medoid.screen import action_sha, checked as native_plan, restore
    from v125_plus_glass_replay.production_renderer import score_cases

    from .calibration_export import Readout, load_coefficients

    class TrackedPolicy(Policy):
        def reset(self):
            self.runtime.memories.events.clear()
            return super().reset()

    device=allocation();assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p,protocol=checked()
    if shard:assert read(proof(0))['eval_plan_sha256']==p['identity_sha256']
    artifact=exported(read(OUT/'dispatch.json')['fit_job'],p)
    job=os.environ['SLURM_JOB_ID'];out=location(shard,job)
    model=dict(arm=ARM,step=5000,sha256=digest(dict(base=p['native'],fit=artifact['sha256'])))
    with claim(OUT,ARM,shard):
        out.mkdir(parents=True)
        state=dict(status='running',phase='renderer',job=job,node=device['NodeList'],model=model,results=[],eval_plan_sha256=p['identity_sha256'])
        write(out/'status.json',state)
        try:
            state['reset']=reset_probe(out/'reset',protocol);state['phase']='restore'
            base=native_plan();rt=restore(out/'runtime',base)
            guard=load_coefficients(artifact['path']);hook=Readout(rt,guard);rt.memories=hook
            assert base['checkpoint_sha256']==p['native'] and rt.teacher is None
            for f in base['clean_replay_fixtures'].values():
                assert action_sha(rt.predict_action(fixture_current(f),f['video_seed']))==f['expected_action_sha256']
            assert rt.model.action_model.routing_trace==list(range(8))*4
            guard.enabled=True;rt.model.requires_grad_(False)
            policy=TrackedPolicy(rt,ARM);install()
            from isolated_render import test_ipc_equivalence

            (out/'IPC').mkdir()
            state['IPC']=test_ipc_equivalence(policy,out/'IPC');state['coefficients_sha256']=artifact['sha256']
            policy.reset();policy.latencies.clear()
            budget=Budget(OUT,ASSETS,limit=LIMIT,per_case=reference.CASE_LIMIT,max_active=1)

            def log(directory,result):
                assert len(hook.events)==(result['steps']+7)//8
                write(directory/'appearance_basis_trace.json',hook.events)

            score_cases(policy,reference.cases_for_shard(protocol,shard),model,protocol,out,ASSETS,budget,state,log,contract=CONTRACT)
            state['status']='completed'
        except BaseException:
            state.update(status='infrastructure_error',error=traceback.format_exc(),no_outcome_imputed=True)
            raise
        finally:
            write(out/'status.json',state)


def audit(shard,job,p,protocol,artifact):
    out=location(shard,job);s=read(out/'status.json')
    assert s['status']=='completed' and s['eval_plan_sha256']==p['identity_sha256']
    assert s['reset']['all_four_exact'] and s['IPC']['bitwise_equal_physical_actions'] and s['coefficients_sha256']==artifact['sha256']
    if shard:assert read(out/'renderer/glass_renderer_contract.json')['identity_sha256']==p['renderer']
    prior=read(reference.BASE/'native_reference_equivalence.json')
    old=reference.historical_rows(prior)
    native_model=dict(arm='none',step=5000,sha256=p['native']);rows=[]
    for case,got in zip(reference.cases_for_shard(protocol,shard),s['results'],strict=True):
        cid=case['case_id'];assert cid==got['case_id']
        destination=ASSETS/'rollouts'/case['suite']/cid
        candidate=check_trial(destination,case,s['model'],protocol['identity_sha256'],require_v94_observer=False)
        assert candidate['success']==got['success'] and candidate['steps']==got['steps']
        assert read(destination/'metadata.json')['eval_plan_sha256']==p['identity_sha256']
        logs=read(destination/'appearance_basis_trace.json')
        assert len(logs)==candidate['action_chunks'] and all(0<=r['alpha']<=BOUND for r in logs)
        candidate.update(source='v134 fixed direct development',intervened_chunks=sum(x['features_changed'] for x in logs))
        native=check_trial(Path(old[cid]['metadata']).parent,case,native_model,prior['old_protocol_sha256'],require_v94_observer=False)
        assert native['metadata_sha256']==old[cid]['metadata_sha256']
        rows.extend((native,candidate))
    assert len(rows)==40
    write(proof(shard),dict(job=job,eval_plan_sha256=p['identity_sha256'],rows=rows))


def dispatch():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT/'dispatch.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=OUT/'dispatch.json';data=read(path) if path.exists() else dict(jobs={})

        def commit(status):
            data.update(utc=now(),status=status,CPU_job=os.environ['SLURM_JOB_ID']);write(path,data)

        while not PLAN.exists():
            stage=admit();commit(stage)
            if stage=='waiting_for_team_capacity':time.sleep(120)
            elif stage!='admitted_fixed_cases':return
        p,protocol=checked()
        while True:
            job=data.get('fit_job')
            if not job:
                placed=submit(['--time-min=00:16:00','--nodelist='+p['replay_node'],str(BASE/'EXPORT_GPU.sbatch')])
                if placed:data['fit_job']=placed;commit('submitted_exact_calibration_replay')
            else:
                seen=observe(job)
                if seen==('COMPLETED','0:0'):
                    artifact=exported(job,p);break
                if seen[0] not in reference.LIVE:
                    data['fit_terminal']=list(seen);commit('calibration_replay_requires_review');return
            time.sleep(30)
        for shard in range(7):
            while not proof(shard).exists():
                key=str(shard);job=data['jobs'].get(key)
                if job:
                    seen=observe(job)
                    if seen==('COMPLETED','0:0'):
                        audit(shard,job,p,protocol,artifact);commit('independently_verified_shard');break
                    if seen[0] not in reference.LIVE:
                        data['scoring_terminal']=list(seen);commit('shard_requires_review');return
                else:
                    placed=submit(['--time-min=00:35:00','--nodelist='+NODES[0],str(BASE/'DEVELOPMENT_GPU.sbatch'),key])
                    if placed:data['jobs'][key]=placed;commit('submitted_fixed_shard')
                time.sleep(30)
        rows=[r for shard in range(7) for r in read(proof(shard))['rows']]
        assert len(rows)==len({(r['arm'],r['case_id']) for r in rows})==280
        metrics={}
        for category in ('Clean','OOD','Light Conditions','Background Textures','Sensor Noise'):
            sub=[r for r in rows if r['category']==category or (category=='OOD' and r['suite']=='plus')]
            metrics[category]=dict(**paired(sub,'none',ARM),successes={a:sum(r['success'] for r in sub if r['arm']==a) for a in ('none',ARM)},
                                   task_cluster_95pp=cluster_interval(sub,'none',ARM))
        write(OUT/'summary.json',dict(utc=now(),eval_plan_sha256=p['identity_sha256'],metrics=metrics,rows=rows))
        commit('completed_all_fixed_development_trials')


if __name__=='__main__':
    cli=ArgumentParser();cli.add_argument('--shard',type=int,choices=range(7))
    args=cli.parse_args()
    dispatch() if args.shard is None else score(args.shard)
