"""CPU-only matched16 state analysis; parameter changes are not control gains."""

import gzip
import hashlib
import io
import json
from math import sqrt
import os
from pathlib import Path

import torch

from .common import BASE, checked, read, sha, write


def load(receipt):
    assert sha(receipt['path'])==receipt['sha256']
    with gzip.open(receipt['path'],'rb') as f:
        raw=f.read()
    assert len(raw)==receipt['uncompressed_bytes']
    assert hashlib.sha256(raw).hexdigest()==receipt['uncompressed_sha256']
    return torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)


def group(name):
    if name.startswith('backbone_interface.extractor.transformer.'):
        assert '.lora_' in name
        return 'video_lora'
    if name.startswith('action_model.bridge.'):
        return 'bridge'
    if name.startswith('action_model.native.'):
        assert '.lora_' in name
        if '.to_q.' in name:
            return 'action_query_lora'
        assert '.to_v.' in name
        return 'action_value_lora'
    raise AssertionError(('Unexpected trainable scope',name))


def measure(parent,base,candidate):
    b=(base.double()-parent.double()).flatten()
    d=(candidate.double()-base.double()).flatten()
    c=b+d
    return dict(elements=b.numel(),baseline_squared_norm=float(b.square().sum()),
                condition_squared_norm=float(d.square().sum()),candidate_squared_norm=float(c.square().sum()),
                baseline_condition_dot=float((b*d).sum()),
                condition_changed_elements=int(torch.count_nonzero(d)))


def combine(rows):
    keys=('elements','baseline_squared_norm','condition_squared_norm','candidate_squared_norm',
          'baseline_condition_dot','condition_changed_elements')
    out={key:sum(r[key] for r in rows) for key in keys}
    for prefix in ('baseline','condition','candidate'):
        out[prefix+'_l2']=sqrt(out[prefix+'_squared_norm'])
        out[prefix+'_rms']=sqrt(out[prefix+'_squared_norm']/out['elements'])
    out['condition_to_baseline_update_l2']=out['condition_l2']/out['baseline_l2'] if out['baseline_l2'] else None
    den=out['baseline_l2']*out['condition_l2']
    out['baseline_condition_cosine']=out['baseline_condition_dot']/den if den else None
    return out


def fingerprint(parameters):
    h=hashlib.sha256()
    for name,value in parameters.items():
        h.update(name.encode())
        h.update(value.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(4)
    p=checked()
    q=read(BASE/'qualification_verified.json')
    assert q['both_arms_passed'] and q['plan']==p['identity_sha256']
    references={
        'parent':p['initialization']['receipt'],
        'baseline':q['results']['matched_native']['checkpoint'],
        'candidate':q['results']['joint_current_key_value']['checkpoint'],
    }
    payload={k:load(v) for k,v in references.items()}
    expected=dict(parent=p['initialization']['fingerprint'],
                  baseline=q['results']['matched_native']['checkpoint_fingerprint'],
                  candidate=q['results']['joint_current_key_value']['checkpoint_fingerprint'])
    params={k:v['parameters'] for k,v in payload.items()}
    assert params['parent'].keys()==params['baseline'].keys()==params['candidate'].keys()
    for label,values in params.items():
        assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in values.values())
        assert fingerprint(values)==expected[label],label
    assert payload['parent']['step']==10000
    assert payload['baseline']['step']==payload['candidate']['step']==10016
    scalars=[]
    products=[]
    for name,parent in params['parent'].items():
        base,candidate=(params[k][name] for k in ('baseline','candidate'))
        assert parent.shape==base.shape==candidate.shape
        scalars.append(dict(name=name,group=group(name),shape=list(parent.shape),**measure(parent,base,candidate)))
        if name.endswith('.lora_A'):
            other=name[:-len('lora_A')]+'lora_B'
            a0,ab,ac=(params[k][name].double() for k in ('parent','baseline','candidate'))
            b0,bb,bc=(params[k][other].double() for k in ('parent','baseline','candidate'))
            assert b0.shape[1]==a0.shape[0]==8
            # Same scale1.0 in the actual LoRALinear; double-precision product
            # differences avoid cancellation. This is not a deployment forward.
            db=(bb-b0)@ab+b0@(ab-a0)
            dc=(bc-bb)@ac+bb@(ac-ab)
            zero=torch.zeros_like(db)
            row=measure(zero,db,db+dc)
            products.append(dict(name=name[:-len('.lora_A')],group=group(name),**row))
            del db,dc,zero
    aggregate={g:combine([r for r in scalars if r['group']==g]) for g in sorted({r['group'] for r in scalars})}
    effective={g:combine([r for r in products if r['group']==g]) for g in sorted({r['group'] for r in products})}
    from collections import Counter
    steps={label:dict(Counter(str(int(v['step'])) for v in x['optimizer']['state'].values())) for label,x in payload.items()}
    result=dict(job=os.environ['SLURM_JOB_ID'],plan=p['identity_sha256'],scope='Actual matched16 checkpoints only, no new optimization or rollout.',
                comparison='condition=candidate16-baseline16; baseline=baseline16-parent10k. Condition is the accumulated trajectory difference including ordinary-loss interactions, not an isolated auxiliary gradient.',
                grouped_parameters=aggregate,grouped_scale1_lora_products=effective,
                parameter_rows=scalars,lora_product_rows=products,optimizer_step_counts=steps,
                input_checkpoint_sha256={k:v['sha256'] for k,v in references.items()},
                fingerprint_verified=True,new_updates=0,new_rollouts=0,
                limitation='FP32 parameter and FP64 mathematicalB@A changes do not establish representation robustness, BF16 output changes, parameter importance or control gains.')
    destination=BASE/'matched16_parameter_effect.json'
    assert not destination.exists()
    write(destination,result)
    print('MATCHED16_PARAMETER_EFFECT_ANALYZED',json.dumps({g:r['condition_l2'] for g,r in aggregate.items()}),flush=True)


if __name__=='__main__':
    main()
