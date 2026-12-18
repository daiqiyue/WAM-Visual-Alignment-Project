"""Read-only actual-memory moments, strict existing336 restoration and nonmutation."""
import argparse
import json
import os
import sys
import time
import traceback
from .common import HERE,gate,read,sha


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    from v21.resource import allocation
    allocation();plan=gate();assert 'torch' not in sys.modules
    if args.check_only:print('Qualified fixed7 endpoints and exact original20 windows before Torch',flush=True);return
    import gc
    import torch
    from v6.checkpoint import load,rng,restore_rng
    from v20.retry1.state_audit import exact
    from v21.evaluation.evaluator import runtime as baseline_factory
    from v26.evaluation.revision2.evaluator import runtime as covariance_factory
    from v26.covariance import targets
    from v16.data import Windows
    from v21.data import AugmentedCache
    from v16.objective import augment_current
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    data=Windows('validation');cache=AugmentedCache(True);output=HERE/'outputs/attempt0';output.mkdir(exist_ok=False)
    status=dict(status='running',GPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=plan['identity_sha256'],models_planned=7,models_completed=0)
    def write_status():
        (output/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    write_status();started=time.monotonic();results=[]

    @torch.no_grad()
    def analyze(spec):
        destination=output/spec['key'];destination.mkdir(exist_ok=False)
        if spec['family']=='Covariance':value=covariance_factory(destination,'covariance_memory',0,False)
        else:value=baseline_factory(destination,spec['mode'],0,False)
        own={n:p for n,p in value.model.named_parameters() if p.requires_grad};assert len(own)==336
        payload=None
        if spec['checkpoint']:
            payload=load(spec['checkpoint'],value);assert payload['step']==spec['step']
            assert set(payload['parameters'])==set(own)
            assert all(torch.equal(p.detach().cpu(),payload['parameters'][n]) for n,p in own.items())
        snapshot={n:p.detach().cpu().clone() for n,p in own.items()}
        value.model.eval();before=rng();versions={n:(id(p),p._version) for n,p in value.model.named_parameters()}
        flags=[(m,m.training) for m in value.model.modules()];hooks=[(m,len(m._forward_hooks),len(m._forward_pre_hooks)) for m in value.model.modules()]
        collected=[];energies=[];relative={d:[] for d in plan['domains']};torch.cuda.reset_peak_memory_stats()
        try:
            for index in plan['validation_indices']:
                item=data.get(index);clean_cov=None;mapping=None
                for domain in plan['domains']:
                    if domain=='clean':current=item['current']
                    elif domain=='official_optical':current,_=cache.get(item,validation=True)
                    else:
                        source=item['current'] if domain=='photometric' else item['background_current']
                        current,_=augment_current(source,1900000+index)
                    features,actual_mapping=value.action_conditioning_pass(current,900+index)
                    memories=value.memories(features,current);assert len(memories)==8
                    assert all(list(m.shape)==[1,784,2048] for m in memories)
                    if mapping is None:mapping=actual_mapping
                    else:assert mapping==actual_mapping
                    cov=targets(memories)
                    if domain=='clean':clean_cov=cov
                    terms=[];layers=[]
                    for k,(c,t) in enumerate(zip(cov,clean_cov)):
                        assert c.dtype==torch.float32 and not c.requires_grad and not t.requires_grad
                        energy=c.square().mean();total=c.square().sum();trace=c.diagonal(dim1=-2,dim2=-1).sum()
                        rank=trace.square()/total.clamp_min(1e-12)
                        loss=((c-t).square().sum(dim=(-2,-1))/t.square().sum(dim=(-2,-1)).clamp_min(1e-12)).mean()
                        assert torch.isfinite(energy) and torch.isfinite(loss) and torch.isfinite(rank)
                        assert 0<=float(rank)<=783.001
                        layers.append(dict(memory_index=k,covariance_energy=float(energy),mean_channel_variance=float(trace/2048),participation_proxy=float(rank),relative_covariance=float(loss)))
                        terms.append(loss)
                    aggregate=float(torch.stack(terms).mean());relative[domain].append(aggregate)
                    energy_mean=float(torch.stack([c.square().mean() for c in cov]).mean())
                    if domain=='clean':energies.append(energy_mean)
                    row=dict(model=spec['key'],family=spec['family'],step=spec['step'],validation_index=index,sample=item['key'],episode_index=item['episode_index'],task_index=item['task_index'],domain=domain,relative_covariance=aggregate,covariance_energy=energy_mean,layers=layers)
                    with (output/'raw.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                    collected.append(row)
                    del features,memories,cov
                del clean_cov
        finally:restore_rng(before)
        assert exact(before,rng()) and all(m.training==flag for m,flag in flags)
        assert versions=={n:(id(p),p._version) for n,p in value.model.named_parameters()}
        assert all(len(m._forward_hooks)==a and len(m._forward_pre_hooks)==b for m,a,b in hooks)
        assert all(p.grad is None for p in value.model.parameters())
        assert all(torch.equal(p.detach().cpu(),snapshot[n]) for n,p in own.items())
        assert [r['sample'] for r in collected if r['domain']=='clean']==spec['reference_samples']
        aggregate={f'mean_{d}_covariance_loss':sum(relative[d])/20 for d in plan['domains']}
        aggregate['mean_clean_covariance_energy']=sum(energies)/20
        if spec['family'] in ['C0','Covariance']:
            reference=read(spec['reference_validation']);assert all(aggregate[k]==reference[k] for k in aggregate),spec['key']
        result=dict(model=spec['key'],family=spec['family'],step=spec['step'],checkpoint_sha256=spec['checkpoint_sha256'],all336_restored_exact=payload is not None,C0_constructor_only=payload is None,
            all_parameter_versions_modes_hooks_and_trainable_values_unchanged=True,all_grad_buffers_None=True,RNG_restored_exact=True,
            measured_windows=20,measured_domains=4,aggregates=aggregate,original5_covariance_scalars_exact=spec['family'] in ['C0','Covariance'],
            probe_peak_allocated_bytes=torch.cuda.max_memory_allocated())
        with (destination/'proof.json').open('x') as f:json.dump(result,f,indent=2)
        return result
    try:
        for spec in plan['models']:
            gc.collect();torch.cuda.empty_cache();result=analyze(spec);results.append(result);gc.collect();torch.cuda.empty_cache()
            status['models_completed']=len(results);write_status();print({k:result[k] for k in ['model','step','aggregates']},flush=True)
        torch.cuda.synchronize();status.update(status='completed_readonly_covariance_probe',results=results,raw_sha256=sha(output/'raw.jsonl'),elapsed_seconds=time.monotonic()-started,new_updates=0,new_rollouts=0,goal_achieved=False)
    except Exception:status.update(status='failed_readonly_diagnostic_not_policy_failure',error=traceback.format_exc());raise
    finally:write_status()


if __name__=='__main__':main()
