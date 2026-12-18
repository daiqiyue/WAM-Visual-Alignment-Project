"""Frozen same-checkpoint memory-route observation; no optimizer or simulator."""
import json
import os
import time
import traceback
import torch
from v33.common import ROOT, allocation, now, write, sha
from v6.data import Windows
from v6.checkpoint import load, rng
from v34.verify_training import same_values
from v67_arps.runtime import Runtime
from v6.readout import tensor_digest
from v68_interface_audit.native_memory_probe import pooled_native32
from v68_interface_audit.probe import seeded_native,state_input
from .attention import capture,summarize
from .common import BASE,ASSETS,plan


def main():
    resources=allocation();torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;p=plan();started=time.monotonic()
    out=ASSETS/('GPU_'+os.environ['SLURM_JOB_ID']);assert not out.exists();out.mkdir(parents=True)
    write(BASE/'GPU_status.json',dict(status='running',phase='loading',GPU_job=os.environ['SLURM_JOB_ID']))
    rt=Runtime(out/'runtime','none',inference=True);rt.model.eval()
    for h in rt._observers:h.remove()
    rt._observers=[]
    assert sha(p['model']['checkpoint'])==p['model']['sha256']
    payload=load(p['model']['checkpoint'],rt);assert payload['step']==20000;del payload
    before=tensor_digest(rt.model);head=rt.model.action_model.native
    old=json.loads((ROOT/'alignment/v68_interface_audit/native_memory_completed.json').read_text())
    reference={(r['index'],r['route']):r for r in old['rows'] if r['stage']=='none20000'}
    data=Windows('validation');rows=[];windows=[]
    for index in p['validation_indices']:
        item=data.get(index);seed=900+index
        features,_=rt.action_conditioning_pass(item['current'],seed)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            _,learned=rt.model.action_model.memory(features)
        memories=dict(native_dense784=features[17],native_pooled32=pooled_native32(features[17]),learned32=learned)
        state=state_input(rt,item)
        for route,context in memories.items():
            before_rng=rng();baseline=seeded_native(rt,context,state,seed)
            assert same_values(before_rng,rng())
            with capture(head) as records:observed=seeded_native(rt,context,state,seed)
            assert torch.equal(baseline,observed) and same_values(before_rng,rng())
            with torch.no_grad(),torch.autocast('cuda',enabled=False):
                for reader,record in records.items():
                    assert all(len(x)==4 for x in record.values())
                    for step in range(4):
                        row=dict(index=index,sample=item['key'],route=route,reader=reader,sampling_step=step,
                            **summarize(*(record[k][step] for k in ['q','k','v','out']),
                                head.model.transformer_blocks[2*reader].attn1.heads,route))
                        rows.append(row)
                        with (out/'attention.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
            # Reproduce the existing same-window diagnostic FM; restore all RNG.
            original_rng=rng()
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            actions=torch.from_numpy(item['actions'])[None].cuda().to(head.dtype)
            mask=torch.from_numpy(item['action_mask'])[None].cuda().float()
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                fm=float(head(context.repeat(4,1,1),actions.repeat(4,1,1),mask.repeat(4,1,1),state.repeat(4,1,1)))
            from v6.checkpoint import restore_rng
            restore_rng(original_rng)
            assert same_values(original_rng,rng())
            expected=reference[index,route]
            assert expected['sample']==item['key']
            assert abs(fm-expected['FM_loss'])<=p['old_FM_absolute_tolerance'],(index,route,fm,expected['FM_loss'])
            windows.append(dict(index=index,sample=item['key'],task_index=item['task_index'],route=route,
                observer_actions_exact=True,observer_RNG_exact=True,FM_loss=fm,old_FM_loss=expected['FM_loss'],
                FM_absolute_difference=abs(fm-expected['FM_loss'])))
            del records
        write(BASE/'GPU_status.json',dict(status='running',phase='observing',GPU_job=os.environ['SLURM_JOB_ID'],
            completed_windows=len(windows)//3,completed_route_samples=len(windows),attention_rows=len(rows)))
        print('OBSERVED',index,item['key'],len(rows),flush=True)
    assert tensor_digest(rt.model)==before
    plan()
    result=dict(status='completed_GPU_read_only_attention_pending_CPU',utc=now(),GPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=p['identity_sha256'],resources=resources,loaded_checkpoint_sha256=p['model']['sha256'],
        model_parameters_unchanged=True,model_parameter_fingerprint=before,windows=windows,
        attention_rows=len(rows),attention_jsonl=str(out/'attention.jsonl'),attention_sha256=sha(out/'attention.jsonl'),
        elapsed_measurement_seconds=time.monotonic()-started,new_training_updates=0,new_rollouts=0,new_checkpoints=0)
    write(out/'completed.json',result)
    write(BASE/'GPU_completed.json',dict(result=str(out/'completed.json'),sha256=sha(out/'completed.json')))
    print('READ_ONLY_ATTENTION_GPU_COMPLETE',flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        write(BASE/('failed_'+os.environ.get('SLURM_JOB_ID','unknown')+'.json'),dict(status='failed',error=traceback.format_exc(),new_training_updates=0))
        raise
