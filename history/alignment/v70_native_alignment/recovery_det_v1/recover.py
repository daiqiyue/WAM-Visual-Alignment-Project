"""Reuse the saved train-only ridge head; validate with deterministic bilinear ops."""
import json,os,time,traceback
import numpy as np
import torch
from v33.common import ROOT,allocation,sha,write,now
from v7.runtime import WarmRuntime
from v6.data import Windows
from v6.readout import tensor_digest
from v67_arps.teacher import Teacher
from .. import spatial as original_spatial
from ..fit_readout import BASE,ASSETS,targets,metrics,gradient_probe
from ..spatial import NativeTeacherProjector
from .spatial import native_teacher_field


def main():
    allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    own=BASE/'recovery_det_v1';p=json.loads((BASE/'readout_plan.json').read_text());repair=json.loads((own/'execution_plan.json').read_text())
    for f,h in {**p['sources'],**repair['sources']}.items():assert sha(ROOT/f)==h,f
    assert 'grid_sampler' in json.loads((BASE/'readout_failed.json').read_text())['traceback']
    torch.manual_seed(70);torch.cuda.manual_seed_all(70)
    test=torch.randn(1,784,17,device='cuda',requires_grad=True)
    with torch.no_grad():expected=original_spatial.native_teacher_field(test.detach())
    actual=native_teacher_field(test);error=float((actual-expected).abs().max());assert error<1e-5
    actual.square().mean().backward();assert test.grad is not None and test.grad.norm()>0 and torch.isfinite(test.grad).all()
    write(own/'GPU_sampler_verified.json',dict(passed=True,CUDA_deterministic_algorithms_enabled=True,forward_max_abs_vs_grid_sample=error,backward_finite_nonzero=True))
    original_spatial.native_teacher_field=native_teacher_field
    torch.manual_seed(0);torch.cuda.manual_seed_all(0);np.random.seed(0)
    out=own/'outputs';assert not out.exists();out.mkdir()
    runtime=WarmRuntime(out,'warm_baseline',0,inference=True);runtime.model.eval().requires_grad_(False)
    train,val=Windows('train'),Windows('validation');checks=[train.get(0)['current'],val.get(0)['current']]
    before=[runtime.predict_action(c,81) for c in checks];actor=tensor_digest(runtime.model.action_model)
    checkpoint=ASSETS/'teacher_readout_ridge.pt';checkpoint_sha=sha(checkpoint)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['plan_sha256']==p['identity_sha256'] and saved['fit_windows']==512 and len(saved['fit_episodes'])==308
    projector=NativeTeacherProjector().cuda().eval().requires_grad_(False);projector.load_state_dict(saved['state_dict'],strict=True)
    teacher=Teacher();rows=[];started=time.monotonic()
    for index in p['validation_indices']:
        item=val.get(index)
        with torch.no_grad():
            features,_=runtime.action_conditioning_pass(item['current'],720000+index)
            prediction=projector(features[17]);target,eligible,_=targets(teacher,item,val)
        rows.append(dict(index=index,sample=item['key'],task_index=item['task_index'],metrics=metrics(prediction,target,eligible)))
        if (index+1)%20==0:print('recovered_validation_windows',index+1,flush=True)
    gradient=gradient_probe(runtime,projector,teacher,train)
    assert tensor_digest(runtime.model.action_model)==actor and sha(checkpoint)==checkpoint_sha
    assert all(np.array_equal(a,runtime.predict_action(c,81)) for a,c in zip(before,checks))
    write(BASE/'readout_completed.json',dict(status='completed',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],original_fit_GPU_job=7153317,
        readout=str(checkpoint),readout_sha256=checkpoint_sha,fit_windows=512,fit_unique_windows=512,fit_episode_count=308,
        fit_patch_pairs=saved['fit_patch_pairs'],ridge_regularizer=None,ridge_regularizer_note='exact scalar not saved before original gradient failure; fixed rule and original fitted weights retained',
        validation_windows=len(rows),validation_episode_count=len({r['sample'].split(':')[0] for r in rows}),validation=rows,
        gradient_probe=gradient,teacher_cost_recovery_scope=teacher.cost(),original_encoder_cost='unavailable original counter; use original Slurm allocation for total cost',
        policy_actions_before_after_exact=True,all_action_weights_unchanged=True,policy_optimizer_updates=0,readout_fits=1,new_rollouts=0,
        recovery_elapsed_seconds=time.monotonic()-started,recovery_plan_sha256=repair['identity_sha256'],
        kernel_repair='same fixed crop and bilinear mapping via deterministic matmul; original head reused, no refit; separate implementation repair, not method gain',
        scope='teacher-readout feasibility, not policy training or robustness result'))
    print('Original ridge head reused; deterministic CUDA backward and full heldout validation verified.',flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        write(BASE/'recovery_det_v1/GPU_failed.json',dict(status='failed',traceback=traceback.format_exc(),policy_updates=0));raise
