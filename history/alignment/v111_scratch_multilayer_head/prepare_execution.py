"""Finalize only a separately admitted fresh-head execution, not old methods."""
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from v33.common import ROOT,sha,digest,write,now
from v34 import safe_storage
from v34.verify_training import same_values
from v6.checkpoint import rng,restore_rng
from v67_arps.utils import fingerprint
from v94_parallel_predictive_evaluation.atomic_scan_recovery.scan import used_bytes
from v107_action_key_main.common import ASSETS as MAIN_ASSETS,plan as main_plan
from .common import BASE,storage_snapshot_lock
from .head import ScratchMultiLayerHead,LAYERS
from .training import update,validate,indices


def tests():
    head=ScratchMultiLayerHead(32,video_dim=32)
    rt=NS(model=head)
    cache=[dict(features={k:torch.randn(784,32)*100 for k in LAYERS},actions=torch.randn(8,8),
        mask=torch.ones(8,8),state=torch.randn(1,16),index=i,sample=f'CPU_fixture{i}',episode_index=i,task_index=i)
        for i in range(3)]
    p=dict(batch_windows=2,action_noise_repeats=2)
    opt=torch.optim.AdamW(head.parameters(),lr=1e-4,betas=(.9,.95),weight_decay=1e-8)
    saved_np=rng()['numpy'];assert indices(3,16,2)==indices(3,16,2)
    assert same_values(saved_np,rng()['numpy'])
    update(rt,cache,0,opt,p)
    saved=dict(model=copy.deepcopy(head.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),rng=rng())
    first=update(rt,cache,1,opt,p)
    expected=dict(model=copy.deepcopy(head.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),rng=rng())
    head.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);restore_rng(saved['rng'])
    second=update(rt,cache,1,opt,p)
    actual=dict(model=copy.deepcopy(head.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),rng=rng())
    assert first==second and same_values(expected,actual)
    before=rng();a=validate(rt,cache,p);assert same_values(before,rng())
    b=validate(rt,cache,p);assert a==b and same_values(before,rng())
    return dict(real_vendor_head_and_actual_new_update_helpers=True,CPU_synthetic_feature_fixture_only=True,
        sample_indices_do_not_consume_global_numpy_RNG=True,
        nonzero_FP32_AdamW_next_update_replay_exact=True,validation_deterministic_RNG_preserved=True,
        actual_full_C0_GPU=False,new_GPU_updates=0,new_rollouts=0)


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_available()
    torch.set_num_threads(2);torch.manual_seed(111)
    assert not (BASE/'execution_plan.json').exists()
    cpu_path=BASE/'CPU_completed.json';cpu=json.loads(cpu_path.read_text())
    assert cpu['identity_sha256']==digest({k:v for k,v in cpu.items() if k!='identity_sha256'})
    assert cpu['status']=='completed_fresh_multilayer_head_CPU_architecture_metadata_capacity_only'
    for name,expected in cpu['sources'].items():assert sha(ROOT/name)==expected,name
    passed=tests();old=main_plan();architecture=cpu['architecture']
    head=ScratchMultiLayerHead(architecture['width'])
    assert head.contract()==architecture['contract']
    initial=fingerprint(head);del head
    for manifest in cpu['cache_manifests'].values():assert sha(manifest['path'])==manifest['sha256']
    safe_storage.BASE=BASE
    with storage_snapshot_lock():
        remaining_main=max(0,old['all_new_reservation_bytes']-used_bytes(MAIN_ASSETS))
        capacity=safe_storage.storage_check(remaining_main+architecture['max_one_full_resume_plus_terminal_inference_and_logs_bytes'])
    sources=cpu['sources'].copy();sources[str(cpu_path.relative_to(ROOT))]=sha(cpu_path)
    sources['alignment/v107_action_key_main/plan.json']=sha(ROOT/'alignment/v107_action_key_main/plan.json')
    for path in BASE.iterdir():
        if path.suffix in ['.py','.sbatch']:sources[str(path.relative_to(ROOT))]=sha(path)
    for manifest in cpu['cache_manifests'].values():
        path=Path(manifest['path']);sources[str(path.relative_to(ROOT))]=sha(path)
    p=dict(version='v111_fresh_head_C0_frozen_readout_baseline',utc=now(),sources=sources,
        head_seed=111000,width=architecture['width'],head_contract=architecture['contract'],initial_head_sha256=initial,
        cache_manifests=cpu['cache_manifests'],maximum_feature_cache_RAM_bytes=50_000_000_000,
        cache_selection_before_training='5000unique cleanwindows if actual dtype size fits50GB, else2500; all308episodes/all3stages, fixed by resource, not loss/success',
        cache_disk_hidden_states=False,validation_indices=old['full_validation_indices'],
        updates=20000,batch_windows=32,action_noise_repeats=4,learning_rate=1e-4,
        validation_steps=[1000,2500,5000,10000,15000,20000],
        checkpoint_selection='Prelocked final20000 only for this exploratory readout baseline; not formal best-checkpoint selection',
        checkpoint_protocol='At most one full resource-resume checkpoint. Final includes fullFP32AdamW/RNG if no guard; otherwise exactFP32inference weights only with no optimizer-resume claim.',
        storage_reservation_bytes=architecture['max_one_full_resume_plus_terminal_inference_and_logs_bytes'],
        storage_bound='16*trainable_parameters bytes +20MB metadata/logs; covers one fullFP32weights+2moments guard and one terminalFP32weights, or one full final',
        capacity=capacity,walltime_guard_seconds=900,initial_GPU_seconds=7200,maximum_resume_guards=1,
        resource='ece/coe-gpu/coe-ice, H100x1/8CPU/96G/2h initial; 3mainx10h +2h =1920GPUminutes. No totalGPUhour cap.',
        encoder='Frozen releasedC0, not the v107 trained models; its old action head is constructed but unused',
        data='CleanLIBERO10 only308train/71validation episodes; releasedC0 sawlibero_all',
        inference='Native4FMsteps/8actions/actionpositions0..7/proprio separate; currentRGB plus future-noise tokens from3layers; original physical action conversion',
        nonzero_restore_smoke='First16retainedheadupdates +two rolledback17th probes in RAM, before remaining19984; actualfullC0integration not implied byCPU',
        role='Independent full-parameter compact-head baseline for original newhead request; frozen encoder is intentional, not an AGRA method',
        original_153M_head_reproduction=False,AGRA_SVAM_actual_integration='not run',
        changes_vs_v107='Different head architecture, input normalization, freeze scope, batch/exposure and LR; no cross-cohort single-loss causal claim',
        old_results_modified=False,old_failed32_continued=False,new_GPU_updates=0,new_rollouts=0,
        clean_admission='After actual final model+CPUproof and fresh capacity/deployment; no OOD before clean. Clean/OOD schedules separate, no old-score relabeling.')
    p['identity_sha256']=digest(p);write(BASE/'execution_plan.json',p)
    write(BASE/'execution_CPU_completed.json',dict(status='completed_new_head_execution_CPU_admission_not_GPU',
        utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=p['identity_sha256'],tests=passed,
        capacity=capacity,architecture=architecture,new_GPU_updates=0,new_rollouts=0))
    print('NEW_HEAD_EXECUTION_CPU_ADMITTED',p['identity_sha256'],flush=True)


if __name__=='__main__':main()
