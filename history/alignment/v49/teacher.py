"""Existing frozen DINOv3-B/16, all196 patch tokens, separate camera frames."""
import json
import numpy as np
import cv2
import torch
from transformers import DINOv3ViTModel
from .common import ROOT,BASE,ASSETS,sha,write

ASSET=ROOT/'alignment/assets/facebook/dinov3-vitb16-pretrain-lvd1689m'

def pixels(rgbs):
    assert all(rgb.shape==(256,256,3) and rgb.dtype==np.uint8 for rgb in rgbs)
    arrays=np.stack([cv2.resize(rgb,(224,224),interpolation=cv2.INTER_AREA) for rgb in rgbs])
    x=torch.from_numpy(arrays.copy()).permute(0,3,1,2).float()/255
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]

class DenseTeacher:
    def __init__(self,kind):
        assert kind=='theia','Legacy probe factory argument only; actual teacher is DINOv3'
        proof=json.loads((BASE/'preflight_completed.json').read_text())
        assert sha(ASSET/'model.safetensors')==proof['teacher_weights_sha256']
        self.model,info=DINOv3ViTModel.from_pretrained(str(ASSET),local_files_only=True,output_loading_info=True,torch_dtype=torch.float32)
        assert not info['missing_keys'] and not info['unexpected_keys'] and not info.get('mismatched_keys')
        self.model.eval().requires_grad_(False).cuda()
        assert self.model.config.hidden_size==768 and self.model.config.patch_size==16 and self.model.config.num_register_tokens==4
        assert not any(p.requires_grad for p in self.model.parameters())
        self.identity=dict(kind='dinov3_dense_patch',model='facebook/dinov3-vitb16-pretrain-lvd1689m',revision='5931719e67bbdb9737e363e781fb0c67687896bc',
            output='last_hidden_state_after_final_norm_excluding_CLS_and4registers',grid='native14x14_patch16',input_hw=224,
            preprocess='same full-frame cv2INTER_AREA224 and ImageNet normalization as existingv3DINOv3teacher; no crop, no camera seam',
            precision='FP32 frozen weights and BF16 autocast; storedBF16 like Theia reference',
            not_old_RobustWAM_CLS_precision_parity=True,dataset_split=json.loads((ROOT/'dataset_split_v3.json').read_text())['identity_sha256'],
            role='exposed_development_only_never_training_target',new_model_downloads=0,
            weights_sha256=proof['teacher_weights_sha256'],config_sha256=sha(ASSET/'config.json'))
        self.cache=ASSETS/'cache/dinov3_dense_patch';self.cache.mkdir(parents=True,exist_ok=False)
        write(self.cache/'identity.json',self.identity)
        self.calls=0;self.repeated=False

    @torch.no_grad()
    def _forward(self,rgbs):
        x=pixels(rgbs).cuda()
        before_cpu=torch.get_rng_state();before_gpu=torch.cuda.get_rng_state()
        with torch.autocast('cuda',dtype=torch.bfloat16):output=self.model(pixel_values=x).last_hidden_state
        self.calls+=1
        assert output.shape==(len(rgbs),201,768) and torch.isfinite(output).all()
        assert torch.equal(before_cpu,torch.get_rng_state()) and torch.equal(before_gpu,torch.cuda.get_rng_state())
        return output[:,5:].reshape(len(rgbs),14,14,768).float()

    @torch.no_grad()
    def encode(self,rgbs):
        value=self._forward(rgbs)
        assert value.flatten(1,2).std(dim=1).mean()>1e-6
        if not self.repeated:
            repeat=self._forward(rgbs)
            error=float((repeat-value).abs().max());assert error<=1e-5
            write(BASE/'repeat_probe.json',dict(passed=True,max_abs_float_patch_difference=error,
                stored_BF16_exact=bool(torch.equal(repeat.to(torch.bfloat16),value.to(torch.bfloat16))),
                no_CPU_or_CUDA_RNG_draws=True,policy_loaded=False))
            self.repeated=True
        return value
