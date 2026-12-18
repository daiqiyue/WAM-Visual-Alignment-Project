"""Independent C0 missing factorial arm; retain exact native training/recovery."""
from argparse import Namespace
import json
import os
from pathlib import Path
import shutil
import numpy as np
import torch
from v6 import train as core
from v6.checkpoint import rng
from v6.storage import link_checkpoint
from v7.train import checked_runtime,optimizer
from v14.data import Windows
from .objective import MODES,update as objective_update,validate
from .prepare_training import ROOT,BASE,sha

COMMON_VALIDATION=['mean_action_loss','mean_photometric_action_loss','mean_background_action_loss',
                   'mean_photometric_readout_error','mean_background_readout_error','mean_video_loss']


def configure(runtime,plan,mode):
    assert mode in MODES and runtime.teacher is None and runtime.video_trainable
    runtime.mode=mode
    runtime.initialization.update(mode=mode,v15_training_plan_sha256=plan['identity_sha256'],
        parent_v14_training_plan_sha256=plan['parent_training_plan_sha256'],scope_plan_sha256=plan['scope_plan_sha256'],
        data_window_plan_sha256=plan['window_plan_sha256'],image_render_plan_sha256=plan['render_plan_sha256'],
        video_update='rank8 Q/V LoRA',action_update='same native C0 base plus rank8 attention LoRA and eight residual depth readers',
        released_C0_prior='libero_all',post_training='LIBERO-10 only',
        data_domain='new native pre-action RGB/proprio; no old LeRobot RGB/proprio equality claimed',
        training_augmentation='v8 photometric on clean',
        effective_readout_alignment_weight=plan['alignment_weights'][mode],
        alignment_target='moving stop-gradient clean student actual cross-attention update',
        unchanged_native_action_positions=True,no_external_teacher_or_projector=True,
        inference='unchanged native four-step action sampler; no renderer, teacher, auxiliary hook or augmented images online')
    return runtime


def run(plan,phase,modes):
    assert phase in ['smoke','full'] and all(mode in MODES for mode in modes)
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    original_write,original_save=core.write,core.save
    total=plan['updates'][phase];active_mode=None;expected_restore={}
    def factory(out,mode,seed):
        runtime=configure(checked_runtime(out,'warm_baseline',seed),plan,mode)
        reference=json.loads((ROOT/plan['initialization_reference']).read_text())
        assert runtime.initial_head_sha256==reference['initial_action_and_bridge_sha256']
        assert sum(p.numel() for p in runtime.e.transformer.parameters() if p.requires_grad)>0
        original_write(out/'initialization.json',runtime.initialization)
        storage=json.loads((ROOT/'alignment/v6/storage.json').read_text())
        assets=Path(storage['assets_root'])/'generated_data'/out.relative_to(ROOT);assets.mkdir(parents=True,exist_ok=True)
        alias=out/'smoke_actions.npy';assert not alias.exists() and not alias.is_symlink();alias.symlink_to(assets/'smoke_actions.npy')
        for name,expected in plan['sources'].items():
            source=ROOT/name;assert sha(source)==expected,name
            destination=out/'source_snapshot_complete'/name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,destination)
        return runtime
    def write(path,value):
        if path.name=='protocol.json':
            value.update(experiment='v15_native_photometric_plus_existing_readout_missing_factorial_arm',
                v15_training_plan_sha256=plan['identity_sha256'],head_lr=1e-5,video_or_method_lr=1e-5,
                initialization='independent same C0 for each arm, never inherit smoke/other-arm weights',
                action_training='.5 clean + .5 training-augmentation action FM; original clean video FM',
                validation='same clean, photometric and background inputs for every arm; fixed held-out20 windows',
                alignment_weight=plan['alignment_weights'][active_mode],external_teacher=False,online_teacher=False,
                native_future_tokens='unchanged current RGB + future Gaussian slots; GT future loss-only',
                action_architecture='original native C0 expert plus already-verified eight residual depth readers',
                intended_validation_steps=plan['validation_steps'][phase],retained_full_checkpoints=[500,1000,2000])
        if path.name=='validation_00000.json':
            if phase=='smoke':
                reference=ROOT/plan['parent_initial_validation']
            elif phase=='full':reference=BASE/'outputs'/plan['labels']['smoke']/active_mode/'seed0/validation_00000.json'
            else:reference=None
            if reference is not None:
                expected=json.loads(reference.read_text())
                for key in COMMON_VALIDATION:assert value[key]==expected[key],('Different initial C0 validation',key)
                assert [r['sample'] for r in value['samples']]==[r['sample'] for r in expected['samples']]
        original_write(path,value)
    def save(path,runtime,opt,step,coverage):
        size=original_save(path,runtime,opt,step,coverage)
        if (phase=='full' and step in [500,1000,2000]) or (phase=='smoke' and step==total):
            target=path.resolve();locked=target.parent/f'step_{step:05d}_locked.pt'
            if not locked.exists():os.link(target,locked)
            alias=path.parent/locked.name
            if not alias.exists():link_checkpoint(alias,locked)
        return size
    def update(runtime,data,item,index,opt,weight,diagnostic=False):
        assert weight==plan['alignment_weights'][runtime.mode]
        row=objective_update(runtime,data,item,index,opt,weight,diagnostic)
        fields=['sample','action_loss','clean_action_loss','augmented_action_loss','alignment_loss','video_loss','grad_norm','augmentation','alignment_weight']
        if index==0:
            parent=json.loads((ROOT/plan['parent_update_log']).read_text().splitlines()[0])
            common=['sample','action_loss','clean_action_loss','augmented_action_loss','alignment_loss','video_loss','augmentation']
            assert all(row[k]==parent[k] for k in common),('First C0 losses/input mismatch',runtime.mode)
            write(BASE/'outputs'/plan['labels'][phase]/runtime.mode/'seed0/first_update_C0_match.json',
                  dict(passed=True,fields=common,parent_source=plan['parent_update_log'],
                       difference='only auxiliary weight0 to0.1; gradient norm intentionally differs'))
        if phase=='full' and index<plan['updates']['smoke']:
            reference=BASE/'outputs'/plan['labels']['smoke']/runtime.mode/'seed0/updates.jsonl'
            expected=json.loads(reference.read_text().splitlines()[index]);assert all(row[k]==expected[k] for k in fields),('Smoke-prefix mismatch',runtime.mode,index)
        if index==total:
            current={k:row[k] for k in fields}
            if runtime.mode not in expected_restore:expected_restore[runtime.mode]=current
            else:
                assert current==expected_restore[runtime.mode],'All next-update losses and augmentations must restore exactly'
                write(BASE/'outputs'/plan['labels'][phase]/runtime.mode/'seed0/restore_loss_checks.json',dict(passed=True,fields=fields,all_losses_and_augmentation_exact=True))
        if phase=='full' and index+1==500:
            validation=Windows('validation');indices=[]
            for task in range(10):
                first=next(i for i,e in enumerate(validation.episodes) if e['task_index']==task);indices.extend([2*first,2*first+1])
            state=rng();flags=[(module,module.training) for module in runtime.model.modules()]
            metrics=validate(runtime,validation,indices)
            runtime.reference_cache.clear()
            for module,flag in flags:module.training=flag
            restored=rng()
            assert state['python']==restored['python'] and state['numpy'][0]==restored['numpy'][0]
            assert np.array_equal(state['numpy'][1],restored['numpy'][1]) and state['numpy'][2:]==restored['numpy'][2:]
            assert torch.equal(state['torch'],restored['torch']) and all(torch.equal(a,b) for a,b in zip(state['cuda'],restored['cuda']))
            assert all(module.training==flag for module,flag in flags)
            out=BASE/'outputs'/plan['labels'][phase]/runtime.mode/'seed0'
            write(out/'validation_00500.json',metrics)
            with (out/'validation_curve.jsonl').open('a') as stream:stream.write(json.dumps(dict(step=500,**{k:v for k,v in metrics.items() if k!='samples'}))+'\n')
            runtime.reference_cache.clear()
            write(out/'validation500_instrumentation.json',dict(passed=True,RNG_unchanged=True,module_modes_restored=True))
        return row
    core.BASE=BASE;core.Runtime=factory;core.Windows=Windows;core.optimizer_for=optimizer
    core.update=update;core.validate=validate;core.write=write;core.save=save
    for active_mode in modes:
        core.run(Namespace(label=plan['labels'][phase],seed=0,updates=total,resume=None,small_fit=False,weight=plan['alignment_weights'][active_mode]),active_mode)
