"""Check branch influence after conversion to the real action-head input dtype."""
import argparse
import json
from pathlib import Path
import sys

import torch
import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'alignment'))
from src.data import LiberoWindows
from evaluate_clean import load_policy


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--run-label',default='v2_optimization100');args=p.parse_args()
    out=ROOT/'alignment/outputs/svam_fusion_audit'/args.run_label;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(8);policy=load_policy('svam_cosmos',out,args.run_label);runtime=policy.runtime
    item=LiberoWindows('train').get(0);current=item['current']
    f,_=runtime.action_conditioning_pass(current,0);features=f[17]
    reference=runtime.svam_reference_features(current)
    prediction=runtime.model.svam_decouplers(features,reference)
    full=runtime.model.svam_fusion(features,prediction)
    zero=runtime.model.svam_fusion(features,{k:torch.zeros_like(v) for k,v in prediction.items()})
    dtype=runtime.model.action_model.dtype
    full_input=full.to(dtype);zero_input=zero.to(dtype)
    state=torch.from_numpy(item['state'])[None].cuda().to(dtype)
    def action(condition):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(31);torch.cuda.manual_seed(31)
            return runtime.model.action_model.predict_action(condition,state)
    a=action(full_input);b=action(zero_input)
    def physical(value):
        x=np.clip(value[0,:,:7].float().cpu().numpy(),-1,1)
        x[:,6]=np.where(x[:,6]<.5,0,1)
        lo,hi=np.asarray(runtime.adapter.stats['min']),np.asarray(runtime.adapter.stats['max'])
        return np.where(runtime.adapter.stats['mask'],.5*(x+1)*(hi-lo)+lo,x)
    result={'run_label':args.run_label,'head_dtype':str(dtype),'sample':item['key'],
            'video_feature_rms':float(features.float().square().mean().sqrt()),
            'fusion_residual_rms':float((full-features.float()).square().mean().sqrt()),
            'branch_ablation_before_cast_max_abs':float((full-zero).abs().max()),
            'branch_ablation_after_cast_max_abs':float((full_input-zero_input).abs().max()),
            'branch_ablation_after_cast_changed_fraction':float((full_input!=zero_input).float().mean()),
            'matched_noise_padded_output_max_abs_difference':float((a.float()-b.float()).abs().max()),
            'matched_noise_real7_normalized_max_abs_difference':float((a[:,:,:7].float()-b[:,:,:7].float()).abs().max()),
            'matched_noise_physical_action_max_abs_difference':float(np.max(np.abs(physical(a)-physical(b)))),
            'matched_noise_physical_actions_equal':bool(np.array_equal(physical(a),physical(b))),
            'source':'trained checkpoint; current-only references; zero predicted semantic/geometry branches'}
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
