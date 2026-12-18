"""Load exactly one pretrained Theia readout without constructing its encoder or network I/O."""
from pathlib import Path
import ast
import json
import torch
from einops.layers.torch import Rearrange
from safetensors import safe_open
from v33.common import ROOT,sha

ASSET=ROOT/'alignment/v6/assets/theia'
TARGET='facebook/dinov2-large'


def load_readout():
    records=json.loads((ROOT/'alignment/v6/evidence/theia_assets.json').read_text())
    for filename in ['config.json','theia_model.py','model.safetensors']:
        expected=next(r for r in records if r['file']==filename)
        assert sha(ASSET/filename)==expected['sha256'],filename
    config=json.loads((ASSET/'config.json').read_text())
    assert config['translator_type']=='lconv' and config['translator_hidden_size_factor']==1.0
    assert config['feature_neck'] is False and config['forward_neck'] is False
    assert config['target_feature_sizes'][TARGET]==[1024,16,16]
    source=(ASSET/'theia_model.py').read_text();tree=ast.parse(source)
    definitions=[node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='LightConvAdapterHead']
    assert len(definitions)==1 and not definitions[0].decorator_list
    # Exact pinned official class only: no AutoModel/processor/encoder constructor or remote import.
    namespace=dict(torch=torch,nn=torch.nn,Rearrange=Rearrange)
    exec(compile(ast.Module(body=definitions,type_ignores=[]),str(ASSET/'theia_model.py'),'exec'),namespace)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4700)
        model=namespace['LightConvAdapterHead'](source_size=(768,14,14),target_size=(1024,16,16),hidden_size_factor=1.0)
    prefix='translator.translator_heads.'+TARGET+'.'
    with safe_open(ASSET/'model.safetensors',framework='pt',device='cpu') as weights:
        names=[n for n in weights.keys() if n.startswith(prefix)]
        state={n[len(prefix):]:weights.get_tensor(n) for n in names}
    assert set(state)==set(model.state_dict()) and state
    model.load_state_dict(state,strict=True);model.eval().requires_grad_(False)
    assert all(torch.isfinite(p).all() and not p.requires_grad for p in model.parameters())
    info=dict(model='theaiinstitute/theia-base-patch16-224-cdiv',revision=records[0]['revision'],
        target_readout=TARGET,teacher_target='Theia-predictedDINOv2-largefeature;notactualDINOv2encoderfeatures',
        source_grid=[14,14],output_grid=[16,16],input_channels=768,output_channels=1024,
        exact_pinned_official_class='LightConvAdapterHead',selected_weight_prefix=prefix,
        loaded_tensors=len(state),parameters=sum(p.numel() for p in model.parameters()),
        encoder_constructed=False,original_image_encoding=False,network_access=False,
        CLS='Cachedpatchesonly;backbone_no_cls=True;fulltranslatoradapter/stemareIdentityforlconv',
        precision='CPUFP32readout_on_existingBF16cachedencoderfeatures;notclaimedbitwiseGPU-BF16equivalent',
        source_code_sha256=sha(ASSET/'theia_model.py'),source_weights_sha256=sha(ASSET/'model.safetensors'))
    return model,info
