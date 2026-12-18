"""CPU admission and tests for a zero-update diagnostic, not policy training."""
import json
import os
from pathlib import Path
import torch
from v33.common import ROOT, sha, digest, write, now
from v34 import safe_storage
from v104_action_key_runtime.test_cpu import tiny_native
from .attention import capture, summarize
from .common import BASE


def tests():
    torch.manual_seed(108);torch.set_num_threads(2)
    head=tiny_native();memory=torch.randn(1,32,32);state=torch.randn(1,1,16)
    initial=torch.get_rng_state().clone()
    expected=head.predict_action(memory,state)
    expected_rng=torch.get_rng_state().clone()
    torch.set_rng_state(initial)
    with capture(head) as records:
        observed=head.predict_action(memory,state)
    assert torch.equal(expected,observed) and torch.equal(expected_rng,torch.get_rng_state())
    rows=[]
    for i,record in records.items():
        assert all(len(x)==4 for x in record.values())
        for step in range(4):
            rows.append(summarize(*(record[k][step] for k in ['q','k','v','out']),
                head.model.transformer_blocks[2*i].attn1.heads,'learned32'))
    # Architecture property, not a claim that arbitrary spatial pooling is safe.
    permutation=torch.arange(31,-1,-1)
    torch.set_rng_state(initial);permuted=head.predict_action(memory[:,permutation],state)
    torch.set_rng_state(initial);duplicated=head.predict_action(memory.repeat_interleave(2,1),state)
    assert torch.allclose(expected,permuted,atol=2e-6,rtol=2e-6)
    assert torch.allclose(expected,duplicated,atol=2e-6,rtol=2e-6)
    try:
        with capture(head):raise RuntimeError('intentional observer failure')
    except RuntimeError:pass
    for i in range(8):
        attn=head.model.transformer_blocks[2*i].attn1
        assert not attn.to_q._forward_hooks and not attn.to_k._forward_hooks and not attn.to_v._forward_hooks
        assert not attn.to_out[0]._forward_pre_hooks
    return dict(real_vendor_reduced_width=True,full_C0=False,all8readers_4steps=True,
        hook_action_and_RNG_exact=True,hook_cleanup_after_exception=True,
        memory_permutation_max_abs=float((expected-permuted).abs().max()),
        uniform_token_duplication_max_abs=float((expected-duplicated).abs().max()),
        maximum_SDPA_relative_L2=max(r['observed_SDPA_relative_L2'] for r in rows),
        policy_updates=0)


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_available()
    assert not (BASE/'plan.json').exists()
    passed=tests()
    old=json.loads((ROOT/'alignment/v68_interface_audit/memory_probe_plan.json').read_text())
    native_plan=json.loads((ROOT/'alignment/v67_arps/experiment_plan.json').read_text())
    sources=native_plan['sources'].copy()
    sources.update(old['sources'])
    extra=['alignment/v68_interface_audit/memory_probe_plan.json',
        'alignment/v68_interface_audit/native_memory_completed.json',
        'alignment/v68_interface_audit/native_memory_probe.py',
        'alignment/v68_interface_audit/probe.py',
        'alignment/v104_action_key_runtime/test_cpu.py',
        'alignment/v67_arps/experiment_plan.json',
        'phase1/vendor/DiT4DiT/DiT4DiT/model/modules/action_model/ActionDiT.py',
        'phase1/vendor/DiT4DiT/DiT4DiT/model/modules/action_model/flow_matching_head/cross_attention_dit.py']
    for f in extra:sources[f]=sha(ROOT/f)
    for path in BASE.iterdir():
        if path.suffix in ['.py','.sbatch']:sources[str(path.relative_to(ROOT))]=sha(path)
    for f,h in sources.items():assert sha(ROOT/f)==h,f
    safe_storage.BASE=BASE;capacity=safe_storage.storage_check(64_000_000)
    value=dict(utc=now(),sources=sources,model=old['model'],validation_indices=old['validation_indices'],
        routes=['native_dense784','native_pooled32','learned32'],readers=list(range(8)),sampling_steps=4,
        metric_scope='All8 action queries, exclude proprio query0; same20clean validation windows/10episodes. FP32 probabilities observed from native BF16 QKV; no attention replacement.',
        output_SDPA_relative_L2_max=.01,old_FM_absolute_tolerance=1e-5,
        observer_actions_and_RNG='Exact in each of60paired seeded samplers',
        policy_updates=0,new_rollouts=0,new_checkpoints=0,new_hidden_state_cache=False,
        admission='Read-only GPU diagnosis only; all further training remains held',
        storage_reservation_bytes=64_000_000,training_admitted=False,
        interpretation='Attention entropy is not information content or control usefulness; pooled32 changes spatial precision; do not infer causal effect of scale from correlation. No loss/teacher/head changes.')
    value['identity_sha256']=digest(value)
    write(BASE/'plan.json',value)
    write(BASE/'CPU_completed.json',dict(status='completed_CPU_read_only_diagnostic_admission',
        CPU_job=os.environ['SLURM_JOB_ID'],utc=now(),CPU_checks=passed,capacity=capacity,
        plan_sha256=value['identity_sha256'],training_admitted=False))
    print('READ_ONLY_ATTENTION_DIAGNOSIS_ADMITTED',flush=True)


if __name__=='__main__':main()
