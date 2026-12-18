"""Read-only loss-component gradients at predeclared endpoints, never an optimizer."""
import argparse
import os
import random
import sys
import time
import traceback
from .common import HERE, ROOT, gate, read


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['C0','v30_05000'], required=True)
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args()
    from v21.resource import allocation
    allocation(); plan = gate()
    assert 'torch' not in sys.modules
    if args.check_only: return
    import numpy as np
    import torch
    from v6.runtime import write
    from v6.checkpoint import rng, restore_rng
    from v20.retry1.state_audit import exact
    from v30.evaluation.evaluator import runtime as factory
    from v21.evaluation.evaluator import checked_load
    from v16.data import Windows
    from v21.data import AugmentedCache
    from v8.train import set_action_noise
    from v12.readout import capture, same_action_noise
    from v30.sampling import sample, consistency
    from v30.routing import auxiliary_visual_route
    from v23.diagnostics.gradient_contract.algebra import add, statistics
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    assert torch.cuda.device_count() == 1 and 'H100' in torch.cuda.get_device_name(0)
    spec = next(m for m in plan['models'] if m['key'] == args.model)
    out = HERE/'outputs'/args.model/'attempt0'; out.mkdir(parents=True, exist_ok=True)
    assert not (out/'status.json').exists(), 'Preserve all attempts; never silently retry'
    status = dict(state='running_readonly_gradient_audit', GPU_job=os.environ['SLURM_JOB_ID'],
        model=args.model, step=spec['step'], completed_windows=0, new_optimizer_updates=0,
        new_rollouts=0, plan_sha256=plan['identity_sha256'])
    started = time.monotonic(); write(out/'status.json',status)
    try:
        random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
        rt = factory(out, 'sampled_visual_gradient_route', 0, False)
        if spec['checkpoint']:
            payload = checked_load(spec['checkpoint'],rt)
            assert payload['step'] == spec['step']; del payload
        named = [(n,p) for n,p in rt.model.named_parameters() if p.requires_grad]
        params = [p for _,p in named]
        assert len(named) == 336 and all(p.dtype == torch.float32 for p in params)
        original = {n:p.detach().cpu().clone() for n,p in named}
        versions = {n:(id(p),p._version,p.requires_grad) for n,p in rt.model.named_parameters()}
        modes = [(m,m.training) for m in rt.model.modules()]
        hooks = [(m,tuple(m._forward_hooks),tuple(m._forward_pre_hooks)) for m in rt.model.modules()]
        initial_rng = rng(); head = rt.model.action_model
        initial_trace = head.routing_trace
        prompts, references = dict(rt.prompt_cache), dict(rt.reference_cache)
        assert head._memories is None and all(p.grad is None for p in params)
        ids = [{id(p) for p in module.parameters() if p.requires_grad} for module in
               [rt.e.transformer,head.bridge,head.native]]
        groups = {label:[i for i,p in enumerate(params) if id(p) in members] for label,members in
                  zip(['video_LoRA','readers','action_LoRA'],ids)}
        groups['shared_representation'] = groups['video_LoRA']+groups['readers']
        groups['all336'] = list(range(336))
        assert {g:len(v) for g,v in groups.items()} == plan['groups']
        assert sum(len(v) for v in ids) == len(set.union(*ids)) == 336
        def grad(loss, retain=False):
            values = torch.autograd.grad(loss,params,allow_unused=True,retain_graph=retain)
            return tuple(None if g is None else g.detach().float().cpu() for g in values)
        def restore_transient():
            for m,flag in modes: m.training = flag
            head.routing_trace = initial_trace
            rt.prompt_cache.clear();rt.prompt_cache.update(prompts)
            rt.reference_cache.clear();rt.reference_cache.update(references)
            restore_rng(initial_rng)
            assert exact(initial_rng,rng()) and head._memories is None
        data = Windows('train'); cache = AugmentedCache(True)
        old = read(ROOT/'alignment/v30/outputs/mechanism_attempt0/GPU_result.json')['samples']
        rows = []; torch.cuda.reset_peak_memory_stats()
        for chosen in plan['samples']:
            index = chosen['training_source_index']; item = data.get(index)
            assert item['key'] == chosen['sample'] and item['split'] == 'train'
            assert item['task_index'] == chosen['task_index'] and item['episode_index'] == chosen['episode_index']
            rt.train_mode(); aug,meta = cache.get(item,index=index)
            assert meta['branch'] == chosen['branch'] and not meta['uses_future']
            features,mapping = rt.action_conditioning_pass(item['current'],100000+index)
            memories = rt.memories(features,item['current'])
            state = torch.from_numpy(item['state'])[None].cuda().to(head.native.dtype)
            set_action_noise(index)
            with capture(head.native) as captured: clean = rt.action_loss(memories,item)
            clean_input = captured.action_inputs[0]
            target,_ = sample(head,memories,state,100001+index,False)
            assert not target.requires_grad
            clean_value = float(clean.detach()); clean_grad = grad(.5*clean)
            del features,memories,captured,clean
            features,augmapping = rt.action_conditioning_pass(aug,100000+index)
            memories = rt.memories(features,aug)
            assert mapping == augmapping and all(m.shape == (1,784,2048) for m in memories)
            set_action_noise(index)
            with capture(head.native) as captured: augmented = rt.action_loss(memories,item)
            assert same_action_noise(clean_input,captured.action_inputs[0])
            augmented_value = float(augmented.detach()); action_grad = add(clean_grad,grad(.5*augmented,True))
            with auxiliary_visual_route(head.native): prediction,_ = sample(head,memories,state,100001+index,True)
            mask = torch.from_numpy(item['action_mask'])[None].cuda()
            auxiliary = consistency(prediction,target,mask)
            auxiliary_value = float(auxiliary.detach())
            unweighted = grad(auxiliary,True)
            weighted = grad(plan['alignment_weight']*auxiliary)
            assert all(weighted[i] is None and unweighted[i] is None for i in groups['action_LoRA'])
            assert any(action_grad[i] is not None and bool(action_grad[i].ne(0).any()) for i in groups['action_LoRA'])
            unweighted_stats = {g:statistics((None,)*336,unweighted,indices)['auxiliary_norm'] for g,indices in groups.items()}
            if args.model == 'C0':
                ref = next(v for v in old if v['training_source_index'] == index)
                assert auxiliary_value == ref['unweighted_sampled_action_MSE']
                assert .5*(clean_value+augmented_value) == ref['action_FM']
                for g in ['video_LoRA','readers','action_LoRA']:
                    assert np.isclose(unweighted_stats[g],ref['auxiliary_group_gradient_norms'][g],rtol=2e-5,atol=1e-10)
            del features,memories,captured,augmented,target,prediction,auxiliary,clean_input,clean_grad,unweighted
            video_value = None; video_grad = (None,)*336
            assert bool(item['future_valid'].all()) == chosen['future_video_loss_available']
            if chosen['future_video_loss_available']:
                value = rt.video_training_pass(item['current'],item['future_rgb'],110000+index)
                assert torch.isfinite(value);video_value = float(value.detach());video_grad = grad(value);del value
            both = add(action_grad,video_grad)
            comparisons = []
            for label,reference in [('half_clean_plus_half_augmented_action',action_grad),('action_plus_available_video',both)]:
                for g,indices in groups.items():
                    comparisons.append(dict(reference=label,parameter_group=g,**statistics(reference,weighted,indices)))
            restore_transient()
            assert versions == {n:(id(p),p._version,p.requires_grad) for n,p in rt.model.named_parameters()}
            assert all(p.grad is None for p in params)
            row = dict(chosen,model=args.model,step=spec['step'],augmentation=meta,clean_action_FM=clean_value,
                augmented_action_FM=augmented_value,unweighted_auxiliary_MSE=auxiliary_value,
                weighted_auxiliary_loss=plan['alignment_weight']*auxiliary_value,video_FM=video_value,
                alignment_weight=plan['alignment_weight'],unweighted_group_norms=unweighted_stats,
                comparisons=comparisons,position_ids=list(range(8)),teacher_detached=True,
                same_action_FM_noise_time=True,direct_aux_head_gradients_absent=True,main_action_head_gradient_nonzero=True,
                RNG_modes_cache_trace_restored=True,new_optimizer_updates=0,new_rollouts=0)
            with (out/'raw.jsonl').open('a') as f:
                import json
                f.write(json.dumps(row)+'\n')
            rows.append(row);status['completed_windows'] += 1;write(out/'status.json',status)
            print(dict(model=args.model,window=item['key'],completed=status['completed_windows']),flush=True)
            del action_grad,weighted,video_grad,both
        restore_transient()
        assert len(rows) == 20
        assert all(torch.equal(p.detach().cpu(),original[n]) for n,p in named)
        assert versions == {n:(id(p),p._version,p.requires_grad) for n,p in rt.model.named_parameters()}
        assert all(tuple(m._forward_hooks)==a and tuple(m._forward_pre_hooks)==b for m,a,b in hooks)
        assert all(m.training==flag for m,flag in modes) and exact(initial_rng,rng())
        assert all(p.grad is None for p in params) and head._memories is None
        proof = dict(passed=True,state='completed_readonly_GPU_pending_CPU',GPU_job=os.environ['SLURM_JOB_ID'],
            model=args.model,step=spec['step'],checkpoint_sha256=spec['checkpoint_sha256'],plan_sha256=plan['identity_sha256'],
            windows=20,all336_values_exact_unchanged=True,all_parameter_identity_version_requires_grad_unchanged=True,
            all_modes_hooks_RNG_caches_trace_restored=True,no_grad_buffer_accumulation=True,
            strict336_checkpoint_restore_exact=bool(spec['checkpoint']),C0_old_forward_and_norm_crosscheck=args.model=='C0',
            new_optimizer_created=False,new_optimizer_updates=0,new_rollouts=0,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),elapsed_seconds=time.monotonic()-started)
        write(out/'read_only_proof.json',proof)
        status.update(state='completed_readonly_GPU_pending_CPU',passed=True)
    except Exception:
        status.update(state='failed_diagnostic_not_policy_failure',error=traceback.format_exc());raise
    finally:
        status['seconds'] = time.monotonic()-started;write(out/'status.json',status)


if __name__ == '__main__': main()
