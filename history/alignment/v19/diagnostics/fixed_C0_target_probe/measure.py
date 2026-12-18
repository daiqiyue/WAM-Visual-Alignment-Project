"""No optimizer and no rollout: verify bypass, restoration and one live graph."""
import datetime
import hashlib
import json
import os
import time
import traceback
import torch
from v19.student import SemanticRuntime
from v19.driver import configure
from v16.data import Windows, augmented_cache
from v6.checkpoint import rng, load
from v8.consistency import memory_consistency
from .reference import current_c0_H17, c0_video_context, same_rng
from .contract import HERE


def structure(runtime):
    return dict(parameters=[(n, id(p), p._version, p.requires_grad) for n,p in runtime.model.named_parameters()],
                modes=[(id(m), m.training) for m in runtime.model.modules()],
                hooks=[(id(m), tuple(m._forward_hooks), tuple(m._forward_pre_hooks), tuple(m._backward_hooks))
                       for m in runtime.model.modules()])


def trainable_digest(runtime):
    value = hashlib.sha256()
    for name, parameter in runtime.model.named_parameters():
        if parameter.requires_grad:
            value.update(name.encode()); value.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return value.hexdigest()


def run(plan, training):
    assert torch.cuda.device_count() == 1 and 'H100' in torch.cuda.get_device_name(0)
    torch.set_num_threads(8); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    target = HERE/'summary.json'; statuspath = HERE/'status.json'
    assert not target.exists() and not statuspath.exists()
    status = dict(state='running', GPU_job=os.environ['SLURM_JOB_ID'], plan_sha256=plan['identity_sha256'],
                  completed_states=[], optimizer_updates=0, rollouts=0)
    statuspath.write_text(json.dumps(status, indent=2)+'\n'); started=time.monotonic()
    try:
        torch.manual_seed(0); torch.cuda.manual_seed_all(0)
        runtime = configure(SemanticRuntime(HERE/'outputs', 'native_memory_theia_current', 0,
                            semantic_weight=training['semantic_weight'], inference=True),
                            training, 'native_memory_theia_current', 'full')
        assert runtime.teacher is None and runtime.semantic_cache is None
        datasets = {split:Windows(split) for split in ['train','validation']}
        anchors={}; rows=[]; changed=0; times=[]
        for step in [0,3500]:
            if step:
                payload=load(plan['checkpoint'],runtime); assert payload['step']==step; del payload
            runtime.model.eval(); original_digest=trainable_digest(runtime)
            for spec in plan['samples']:
                item=datasets[spec['split']].get(spec['index']); assert item['key']==spec['sample']
                features,_=runtime.action_conditioning_pass(item['current'],spec['noise_seed'])
                normal=features[17].detach()
                if step==0:
                    anchors[spec['split'],spec['index']]=normal.cpu().clone()
                    assert all(torch.equal(m,normal) for m in runtime.memories(features,item['current']))
                before=structure(runtime); before_rng=rng(); torch.cuda.synchronize(); tick=time.perf_counter()
                fixed=current_c0_H17(runtime,item['current'],spec['noise_seed'])
                torch.cuda.synchronize(); times.append(time.perf_counter()-tick)
                assert before==structure(runtime) and same_rng(before_rng,rng())
                assert torch.equal(fixed.cpu(),anchors[spec['split'],spec['index']]), ('Fixed C0 mismatch',step,spec)
                repeated,_=runtime.action_conditioning_pass(item['current'],spec['noise_seed'],layers=(17,))
                assert torch.equal(repeated[17],normal), ('Student forward altered by reference',step,spec)
                different=int(torch.count_nonzero(normal.cpu()!=anchors[spec['split'],spec['index']]))
                if step:changed+=int(different>0)
                rows.append(dict(step=step,**spec,fixed_equals_original_C0=True,student_forward_unchanged=True,
                                 RNG_modes_hooks_parameter_ids_and_versions_restored=True,student_elements_different_from_C0=different))
                del features,normal,fixed,repeated
            assert trainable_digest(runtime)==original_digest
            status['completed_states'].append(step);statuspath.write_text(json.dumps(status,indent=2)+'\n')
            print(json.dumps(dict(step=step,windows=23,exact_C0_checks=True)),flush=True)
        assert changed>0, 'Loaded student features unexpectedly equal initialization everywhere'
        # Exercise an exception inside the bypass, with training modes active.
        runtime.train_mode(); before=structure(runtime); before_rng=rng()
        class Sentinel(Exception): pass
        try:
            with c0_video_context(runtime): raise Sentinel()
        except Sentinel: pass
        assert before==structure(runtime) and same_rng(before_rng,rng())
        item=datasets['train'].get(0)
        try: current_c0_H17(runtime,item,100000)
        except AssertionError: pass
        else: raise AssertionError('Full training window was accepted by current-only reference')
        assert before==structure(runtime) and same_rng(before_rng,rng())
        # The reference runs between a checkpointed student forward and backward.
        # This tests restoration during a live graph without any optimizer step.
        runtime.model.zero_grad(set_to_none=True); digest_before=trainable_digest(runtime)
        augmented,_=augmented_cache().get(item,index=0)
        features,_=runtime.action_conditioning_pass(augmented,100000)
        memories=runtime.memories(features,augmented); before=structure(runtime); before_rng=rng()
        fixed=current_c0_H17(runtime,item['current'],100000)
        assert before==structure(runtime) and same_rng(before_rng,rng())
        assert torch.equal(fixed.cpu(),anchors['train',0])
        loss=memory_consistency(memories,[fixed]*8); assert torch.isfinite(loss)
        loss.backward(); torch.cuda.synchronize()
        positive={n:float(p.grad.float().norm()) for n,p in runtime.model.named_parameters()
                  if p.requires_grad and p.grad is not None and float(p.grad.float().norm())>0}
        video={n:g for n,g in positive.items() if 'lora_' in n and not n.startswith('action_model.')}
        bridge={n:g for n,g in positive.items() if n.startswith('action_model.bridge.')}
        assert video and bridge
        assert not any(n.startswith(('action_model.native.','theia_projector.')) for n in positive)
        assert not any(p.grad is not None for p in runtime.model.parameters() if not p.requires_grad)
        assert trainable_digest(runtime)==digest_before
        result=dict(state='completed_read_only_fixed_C0_interface_probe',GPU_job=os.environ['SLURM_JOB_ID'],
            checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=plan['identity_sha256'],
            elapsed_seconds=time.monotonic()-started,states=[0,3500],windows=23,validation_windows=20,validation_episodes=10,
            exact_C0_comparisons=len(rows),every_fixed_reference_exact=True,student_features_changed_at3500=changed,
            every_student_forward_exact_after_reference=True,every_RNG_mode_hook_parameter_identity_version_restored=True,
            trainable_parameter_bytes_unchanged=True,exception_restoration_passed=True,full_window_rejected=True,
            graph_checkpoint_backward_after_reference_passed=True,reference_requires_grad=False,
            auxiliary_loss=float(loss.detach()),auxiliary_video_LoRA_nonzero=video,auxiliary_bridge_nonzero=bridge,
            auxiliary_no_direct_native_action_or_projector_gradient=True,
            reference_forward_seconds=times,peak_Torch_allocated_bytes=torch.cuda.max_memory_allocated(),
            optimizer_updates=0,rollouts=0,hidden_states_on_disk=0,next_method_selected=False,
            limits='Interface evidence only: no optimizer update, no fixed-target training/save/restore, no native action sampling, no control-benefit evidence. Repeated contexts are not independent demonstrations.')
        with (HERE/'checks.json').open('x') as stream:stream.write(json.dumps(rows,indent=2)+'\n')
        with target.open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
        status.update(state=result['state'],elapsed_seconds=result['elapsed_seconds'])
    except Exception:
        status.update(state='failed_new_probe_not_training',error=traceback.format_exc());raise
    finally:
        statuspath.write_text(json.dumps(status,indent=2)+'\n')

