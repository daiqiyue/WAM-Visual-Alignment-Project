"""Frozen depth-only anyview backbone+DPT from existing DA3 weights; no policy or network."""
from pathlib import Path
import json
import sys
import torch
from safetensors import safe_open
from accelerate import init_empty_weights
from v33.common import ROOT,sha
VENDOR=ROOT/'alignment/vendor/S-VAM/Depth-Anything-3/src'
sys.path.insert(0,str(VENDOR))
ASSET=ROOT/'alignment/assets/depth-anything/DA3NESTED-GIANT-LARGE'


def asset_record(filename):
    records=json.loads((ROOT/'alignment/teacher_asset_manifest.json').read_text())['assets']
    value=next(r for r in records if r['repo_id']=='depth-anything/DA3NESTED-GIANT-LARGE' and r['file']==filename)
    assert value['status']=='verified';return value


def build_meta():
    from depth_anything_3.model.dinov2.dinov2 import DinoV2
    from depth_anything_3.model.dualdpt import DualDPT
    config=json.loads((ASSET/'config.json').read_text())['config']['anyview']
    backbone_args={k:v for k,v in config['net'].items() if k!='__object__'}
    head_args={k:v for k,v in config['head'].items() if k!='__object__'}
    assert backbone_args['out_layers']==[19,27,33,39] and head_args['dim_in']==3072
    with init_empty_weights(include_buffers=False):
        backbone=DinoV2(**backbone_args);head=DualDPT(**head_args)
    return dict(backbone=backbone,head=head),dict(backbone=backbone_args,head=head_args)


def inspect_header():
    modules,config=build_meta();selected={}
    with safe_open(ASSET/'model.safetensors',framework='pt',device='cpu') as f:
        for component,module in modules.items():
            prefix='model.da3.'+component+'.';keys={k[len(prefix):]:k for k in f.keys() if k.startswith(prefix)}
            expected=module.state_dict();assert set(keys)==set(expected),(component,set(keys)^set(expected))
            assert all(tuple(f.get_slice(keys[name]).get_shape())==tuple(tensor.shape) for name,tensor in expected.items())
            selected[component]=dict(prefix=prefix,tensors=len(expected),parameters=sum(p.numel() for p in module.parameters()))
    return dict(config=config,components=selected,source='depth-onlyrelativeanyview; no metric/pose/GS branch; not fullnestedAPI output')


class DepthTeacher:
    def __init__(self,proof):
        from depth_anything_3.utils.io.input_processor import InputProcessor
        modules,config=build_meta()
        expected=proof['model_header']
        with safe_open(ASSET/'model.safetensors',framework='pt',device='cpu') as f:
            for component,module in modules.items():
                prefix='model.da3.'+component+'.'
                state={key[len(prefix):]:f.get_tensor(key) for key in f.keys() if key.startswith(prefix)}
                assert len(state)==expected['components'][component]['tensors']
                module.load_state_dict(state,strict=True,assign=True)
                module.eval().requires_grad_(False).to(device='cuda',dtype=torch.float32)
                assert all(torch.isfinite(p).all() and not p.requires_grad for p in module.parameters())
                del state
        self.backbone,self.head=modules['backbone'],modules['head'];self.processor=InputProcessor()
        self.identity=dict(revision=asset_record('model.safetensors')['revision'],weights_sha256=proof['weights_sha256'],
            model='DA3NESTED-GIANT-LARGE_depth-only_anyview',config=config,header=expected,
            process_res=504,process_res_method='upper_bound_resize',normalization='officialInputProcessorImageNet',
            cameras='independentsequences, no seam resize or cross-camera mixing',frames='T0and+2jointsequence;twoframespreserveorder',
            precision='FP32weights/BF16backboneautocast;FP32DPT onfloat32features',
            target='positive relative depth, logcentered jointly per2-framesequence; no metricdepth claim',
            no_metric_pose_GS=True,teacher_labels_only=True,policy_loaded=False,network_access=False)

    @torch.no_grad()
    def encode(self,images):
        assert len(images)==2 and all(v.shape==(256,256,3) for v in images)
        inputs,ext,intr=self.processor(list(images),process_res=504,process_res_method='upper_bound_resize',num_workers=1,sequential=True)
        assert ext is None and intr is None and inputs.shape==(1,2,3,504,504)
        inputs=inputs.cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            features,_=self.backbone(inputs,ref_view_strategy='saddle_balanced')
        assert len(features)==4 and all(f[0].shape==(1,2,1296,3072) for f in features)
        with torch.autocast('cuda',enabled=False):
            result=self.head([(f[0].float(),f[1]) for f in features],504,504,patch_start_idx=0)
        value=result['depth']
        if value.ndim==5:
            assert value.shape[2]==1;value=value.squeeze(2)
        assert value.shape==(1,2,504,504) and torch.isfinite(value).all() and (value>0).all()
        value=value[0].float();log=value.log();center=log.flatten().median();normalized=log-center
        pooled=torch.nn.functional.adaptive_avg_pool2d(normalized[:,None],(14,14)).squeeze(1)
        assert torch.isfinite(pooled).all()
        return dict(normalized_log_depth=normalized.cpu().to(torch.float16),pooled_log_depth=pooled.cpu(),
            raw_positive_depth_range=[float(value.min()),float(value.max())],joint_log_median=float(center),
            source_grid=[504,504],pooled_grid=[14,14],relative_depth_not_metric=True)
