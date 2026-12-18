"""Separate numerical compatibility audit, with identical image/noise/head inputs."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'alignment'))
from src.data import LiberoWindows
from src.runtime import CosmosRuntime
from wrappers.models import DiT4DiT


@torch.no_grad()
def main():
    out=ROOT/'alignment/outputs/C0_interface_audit';out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(8);data=LiberoWindows('train');current=data.get(0)['current']
    adapter=DiT4DiT(out);model=adapter.model;e=model.backbone_interface.extractor
    native_head=copy.deepcopy(model.action_model)
    native_dtype=str(next(native_head.parameters()).dtype)
    image=adapter.image(current);x=torch.from_numpy(image.copy()).permute(2,0,1)[None,None].float()/255
    generator=torch.Generator(device='cuda').manual_seed(17)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        e(prompts=[current.instruction],videos=x,height=224,width=448,num_inference_steps=1,generator=generator,num_frames_out=5,gt_future_videos=None,return_pred_future_video=False,conditional_frame_timestep=float(adapter.config.framework.cosmos25.conditional_frame_timestep))
    native_feature=e._cached_hidden[-1].detach().clone()
    runtime=CosmosRuntime.__new__(CosmosRuntime)
    runtime.out=out;runtime.adapter=adapter;runtime.model=model;runtime.e=e;runtime.mode='C0_interface';runtime.video_trainable=False;runtime.prompt_cache={};runtime.lora_names=[]
    runtime.c0=json.loads((ROOT/'alignment/configs/C0.json').read_text())
    e._hook_handle.remove();e._hook_handle=None;e._cached_hidden.clear()
    model.action_model.float();model.eval().requires_grad_(False)
    features,mapping=runtime.action_conditioning_pass(current,17);condition=features[17]
    state=np.stack([np.sin(current.proprio),np.cos(current.proprio)],axis=-1).reshape(1,1,-1)
    noise=torch.randn((1,8,8),generator=torch.Generator(device='cuda').manual_seed(19),device='cuda',dtype=torch.float32)
    original_randn=torch.randn
    def matched_noise(*args,**kwargs):
        if kwargs.get('size')==(1,8,8):return noise.to(device=kwargs['device'],dtype=kwargs['dtype']).clone()
        return original_randn(*args,**kwargs)
    torch.randn=matched_noise
    try:
        native_actions=native_head.predict_action(native_feature,torch.from_numpy(state).cuda().to(native_feature.dtype))
        float_actions=model.action_model.predict_action(native_feature.float(),torch.from_numpy(state).cuda().float())
        adapted_actions=model.action_model.predict_action(condition.float(),torch.from_numpy(state).cuda().float())
    finally:torch.randn=original_randn
    result={'C0':runtime.c0['identity_sha256'],'native_action_dtype':native_dtype,'training_action_dtype':str(next(model.action_model.parameters()).dtype),
            'native_feature_shape':list(native_feature.shape),'adapted_feature_shape':list(condition.shape),
            'native_custom_feature_max_abs':float((native_feature-condition).abs().max()),
            'native_custom_feature_relative_l2':float((native_feature.float()-condition.float()).norm()/native_feature.float().norm()),
            'native_custom_feature_cosine':float(F.cosine_similarity(native_feature.float().flatten(),condition.float().flatten(),dim=0)),
            'same_features_and_noise_head_precision_max_abs':float((native_actions.float()-float_actions).abs().max()),
            'same_noise_end_to_end_action_max_abs':float((native_actions.float()-adapted_actions).abs().max()),
            'mapping':mapping,'matched_initial_action_noise':True,'no_GT_future_input':True,
            'native_actions':native_actions.float().cpu().tolist(),'adapted_actions':adapted_actions.float().cpu().tolist()}
    (out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if 'actions' not in k}),flush=True)


if __name__=='__main__':main()
