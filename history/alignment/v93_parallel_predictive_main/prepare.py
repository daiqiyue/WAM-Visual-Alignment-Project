"""CPU admission: real qualification proofs, data coverage and hard capacity."""
import json
import os
from pathlib import Path

from v33.common import ROOT,SHARED,sha,digest,write,now
from v34 import safe_storage
from v6.data import Windows

BASE=ROOT/'alignment/v93_parallel_predictive_main'


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    qp=ROOT/'alignment/v91_parallel_predictive_qualification/plan.json'
    qf=ROOT/'alignment/v91_parallel_predictive_qualification/completed.json'
    qualification=json.loads(qf.read_text())
    assert qualification['status']=='completed_all3_bounded16_GPU_CPU_verified'
    assert qualification['common_initialization_exact'] and qualification['actual_post16_action_to_state_gradient_positive_all']
    compression=ROOT/'alignment/v92_checkpoint_io/completed.json'
    assert json.loads(compression.read_text())['status']=='completed_CPU_actual_nonzero_checkpoints_lossless_roundtrip'
    old=json.loads(qp.read_text())
    for name,expected in old['sources'].items():assert sha(ROOT/name)==expected,name
    for model in qualification['results']:
        assert sha(model['checkpoint']['path'])==model['checkpoint']['sha256']
    # Conservative uncompressed bounds: 3x150MB analysis-only +3x450MB full,
    # plus2.1GB future videos/metadata and50MB logs. Compression savings unused.
    reserve=3_950_000_000
    safe_storage.BASE=BASE
    capacity=safe_storage.storage_check(reserve)
    data=Windows('train');validation=Windows('validation')
    assert len(data.episodes)==308 and len(validation.episodes)==71
    assert not {r['episode_index'] for r in data.episodes}&{r['episode_index'] for r in validation.episodes}
    specs=[data.spec(i) for i in range(5000)]
    coverage=dict(episodes=len({r['episode_index'] for r in specs}),
        windows=len({(r['episode_index'],r['frame']) for r in specs}),
        per_task={str(t):sum(r['task_index']==t for r in specs) for t in range(10)},
        role='Deterministic sampler forecast only, not completed training')
    assert coverage['episodes']==308
    evaluation=json.loads((ROOT/'alignment/v80_native7500_evaluation/evaluation_plan.json').read_text())
    protocol=dict(status='locked_before_new_control_outcomes',utc=now(),cases=evaluation['cases'],
        selected_checkpoint_step=5000,arms=['none','current','future'],
        scope='Exposed LIBERO10/Long development:20clean+120Plus visual cases per model. Not fullPlus or unseenfinal.',
        case_source_sha256=sha(ROOT/'alignment/v80_native7500_evaluation/evaluation_plan.json'),
        no_policy_outcome_selection=True,no_new_rollouts_submitted=True)
    protocol['identity_sha256']=digest(protocol)
    write(BASE/'evaluation_protocol.json',protocol)
    sources=dict(old['sources'])
    for directory in ['v90_parallel_predictive_policy','v92_checkpoint_io','v93_parallel_predictive_main']:
        for path in (ROOT/'alignment'/directory).iterdir():
            if path.is_file() and path.suffix in ['.py','.sbatch']:
                sources[str(path.relative_to(ROOT))]=sha(path)
    for path in [qf,qp,compression,ROOT/'alignment/v93_parallel_predictive_main/evaluation_protocol.json',
                 ROOT/'alignment/v3/data.py',ROOT/'alignment/v3/common.py',ROOT/'alignment/v6/storage.py']:
        sources[str(path.relative_to(ROOT))]=sha(path)
    p=dict(version='v93_clean_parallel_predictive5000',utc=now(),seed=0,arms=['none','current','future'],
        qualification_plan=str(qp.relative_to(ROOT)),qualification_completed=str(qf.relative_to(ROOT)),
        sources=sources,updates=5000,alignment_weight=.1,save_steps=[1000,5000],
        full_validation_indices=list(range(142)),short_validation_indices=old['validation_indices'],
        full_validation_steps=[1000,5000],short_validation_steps=[500,1500,2000,2500,3000,3500,4000,4500],
        maximum_validation_degradation_ratio=10,maximum_one_checkpoint_bytes=450000000,
        new_training_and_evaluation_reservation_bytes=reserve,shared_cap_bytes=400000000000,
        data='Only308cleanLIBERO10train episodes;71independentvalidationepisodes. Originalv6task/stage sampler and labels.',
        planned_coverage=coverage,old_model_continuation=False,
        initialization='FreshC0perarm; first16 must exactly reproduce own qualified parameter/AdamW/RNG state, then load that same state as cold-loader proof.',
        parameter_scope='Originalpretrained actionbase frozen,Q/VLoRA+videoLoRA+original8bridge trainable; addedPredictiveState/reader/lossheads trainable; no scratch/fullnativehead claim.',
        learning_rates='Originalmodules1e-5,newmodules1e-4; same v90 optimizer and v67 update as qualification; no scheduler or W.',
        checkpoint1000='All trainables, no AdamW; inference/analysis only, strictloader rejects training resume.',
        checkpoint5000='All trainables and exactFP32AdamW/RNG, lossless gzip; real roundtrip required.',
        interrupted_before5000='No automatic restart or resume from1000. Qualified16 exact state remains; any recovery must explicitly preserve source and budget.',
        evaluation_protocol_sha256=protocol['identity_sha256'],evaluation_selection='5000fixedbeforeoutcomes; validation not Plus/v3final used; no control scores available.',
        expected_GPU_update_seconds_from16={'none':.979,'current':1.617,'future':1.240},
        Slurm='ece/coe-gpu/coe-ice,oneH100perarm,4hperjob;3concurrent=720reservedGPUrunminutes below1920QoSlimit. No GPU-hour spending cap.',
        role='New controlled single-seed full-data experiment after completed interface/restore diagnosis. Not continuation of failed32 models.')
    p['identity_sha256']=digest(p)
    assert not (BASE/'plan.json').exists()
    write(BASE/'plan.json',p)
    write(BASE/'CPU_admission_completed.json',dict(status='admitted_after_all3_real_qualifications_and_lossless_check',
        CPU_job=os.environ.get('SLURM_JOB_ID'),plan_sha256=p['identity_sha256'],capacity=capacity,
        planned_coverage=coverage,new_training_updates=0,new_rollouts=0))
    print('ADMITTED5000',p['identity_sha256'],coverage,flush=True)


if __name__=='__main__':main()
