"""Real completed qualification gate, old baseline audit and bounded storage."""
import json,os
from pathlib import Path
from v33.common import ROOT,write,sha,digest,now
from v34 import safe_storage
from v6.data import Windows
from .reuse import audit

BASE=Path(__file__).parent


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    qp=ROOT/'alignment/v98_native_relation_qualification/plan.json';qf=ROOT/'alignment/v98_native_relation_qualification/completed.json'
    q=json.loads(qf.read_text());assert q['status']=='completed_all3_native_relation16_GPU_CPU_verified'
    assert q['common_initialization_exact'] and q['retained_updates']==48 and q['actual_step_calls']==54
    old=json.loads(qp.read_text())
    for f,h in old['sources'].items():assert sha(ROOT/f)==h,f
    baseline=audit(next(r for r in q['results'] if r['arm']=='none'));write(BASE/'baseline_reuse_audit.json',baseline)
    # Bound every checkpoint by its actual qualified uncompressed full state,
    # even analysis-only files; add growth for5000 coverage strings and sources.
    cps=sum(r['checkpoint']['uncompressed_bytes']+1000000 for r in q['results'])
    reserve=3*cps+2_100_000_000+100_000_000
    safe_storage.BASE=BASE;capacity=safe_storage.storage_check(reserve)
    train,val=Windows('train'),Windows('validation')
    assert len(train.episodes)==308 and len(val.episodes)==71
    assert not {e['episode_index'] for e in train.episodes}&{e['episode_index'] for e in val.episodes}
    specs=[train.spec(i) for i in range(5000)]
    coverage=dict(episodes=len({s['episode_index'] for s in specs}),windows=len({(s['episode_index'],s['frame']) for s in specs}),
        role='Sampler forecast, not completed training')
    assert coverage['episodes']==308
    sources=old['sources'].copy()
    for p in [qp,qf,ROOT/'dataset_split_v3.json',ROOT/'alignment/v72_native_anchor/none_2500_verified.json',ROOT/'alignment/v72_native_anchor/none_5000_verified.json']:
        sources[str(p.relative_to(ROOT))]=sha(p)
    for p in BASE.iterdir():
        if p.suffix in ['.py','.sbatch']:sources[str(p.relative_to(ROOT))]=sha(p)
    protocol=json.loads((ROOT/'alignment/v93_parallel_predictive_main/evaluation_protocol.json').read_text())
    evaluation=dict(utc=now(),cases=protocol['cases'],selected_checkpoint_step=5000,arms=old['arms'],
        scope='Previously exposed LIBERO10/Long development subset:20clean+120visualPlus perarm, not fullPlus/unseenfinal. Cases/seed protocol reused, outcome not used for selection.',
        source_sha256=sha(ROOT/'alignment/v93_parallel_predictive_main/evaluation_protocol.json'),new_rollouts_submitted=False)
    evaluation['identity_sha256']=digest(evaluation);write(BASE/'evaluation_protocol.json',evaluation)
    sources[str((BASE/'evaluation_protocol.json').relative_to(ROOT))]=sha(BASE/'evaluation_protocol.json')
    plan=dict(utc=now(),version='v99_native_memory_current_future_relation5000',sources=sources,arms=old['arms'],seed=0,
        qualification_plan=str(qp.relative_to(ROOT)),qualification_completed=str(qf.relative_to(ROOT)),
        updates=5000,alignment_weight=old['alignment_weight'],same_optimizer_and_update_implementation=True,
        baseline_reuse=baseline,main_training_arms=['current','future'] if baseline['admitted'] else old['arms'],
        full_validation_indices=list(range(142)),short_validation_indices=[x['index'] for x in json.loads((ROOT/'alignment/v97_temporal_correspondence/plan.json').read_text())['samples']['validation']],
        full_validation_steps=[2500,5000],short_validation_steps=[500,1000,1500,2000,3000,3500,4000,4500],save_steps=[1000,2500,5000],
        maximum_validation_degradation_ratio=10.,all_new_reservation_bytes=reserve,maximum_all_arms_checkpoint_raw_bound=cps,
        data='Only308cleanLIBERO10train episodes,71independentvalidation; originaltask/stagesampler. NoPlusimages/operators/augmentation/W.',
        planned_coverage=coverage,selected_evaluation_step=5000,evaluation_protocol_sha256=evaluation['identity_sha256'],
        budget='Fixed5000 matching prior predictive experiment, not extendingfailed32. No automatic further steps. Clean/learning evidence reviewed before any future extension.',
        teacher='ExistingfrozenVJEPA2 four-framecausalclips,currentandnear[2,4,6,8],train-onlystats,loss-only; no online teacher.',
        interface='Originalnative784/8residualreaders/QVLoRA/videoLoRA, no newactionhead or learnedstatebranch. Temporalrelationonly changes teacher matrix vs matchedcurrent control.',
        checkpoint='LosslessFP32parameters;1000/2500analysis-only,nooptimizer;5000fullAdamW/RNG and actual restore/actions exact.',
        Slurm='ece/coe-gpu/coe-ice,oneH100/task,4h. GPUs never on login; no cumulativeGPU-hourcap.',
        previous_results_preserved=True,comparison='C0,data,sampler,head,trainables,LR and lossweightfixed; current/future labels are singlefactor. Oldv94 architecture differs; historical comparison only.')
    plan['identity_sha256']=digest(plan);assert not (BASE/'plan.json').exists();write(BASE/'plan.json',plan)
    write(BASE/'prepare_completed.json',dict(status='admitted_after_actual_three_qualifications',CPU_job=os.environ.get('SLURM_JOB_ID'),
        plan_sha256=plan['identity_sha256'],capacity=capacity,baseline_reuse_admitted=baseline['admitted'],new_training_updates=0,new_rollouts=0))
    print('ADMITTED_FIXED5000',plan['identity_sha256'],'reusebaseline',baseline['admitted'],flush=True)


if __name__=='__main__':main()
