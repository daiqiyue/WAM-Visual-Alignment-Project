"""One frozen published Theia CLIP translator, not an actual CLIP image encoder."""
import ast
import json
import torch
from einops.layers.torch import Rearrange
from safetensors import safe_open
from v33.common import ROOT, sha


def load_readout():
    base = ROOT / 'alignment/v6/assets/theia'
    records = json.loads((ROOT / 'alignment/v6/evidence/theia_assets.json').read_text())
    for name in ['config.json', 'theia_model.py', 'model.safetensors']:
        assert sha(base / name) == next(x['sha256'] for x in records if x['file'] == name)
    config = json.loads((base / 'config.json').read_text())
    target = 'openai/clip-vit-large-patch14'
    assert config['target_feature_sizes'][target] == [1024, 16, 16]
    assert config['translator_type'] == 'lconv' and not config['feature_neck'] and not config['forward_neck']
    tree = ast.parse((base / 'theia_model.py').read_text())
    nodes = [x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'LightConvAdapterHead']
    assert len(nodes) == 1 and not nodes[0].decorator_list
    namespace = dict(torch=torch, nn=torch.nn, Rearrange=Rearrange)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(base / 'theia_model.py'), 'exec'), namespace)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6100)
        model = namespace['LightConvAdapterHead']((768, 14, 14), (1024, 16, 16), 1.)
    prefix = 'translator.translator_heads.' + target + '.'
    with safe_open(base / 'model.safetensors', framework='pt', device='cpu') as weights:
        state = {k[len(prefix):]: weights.get_tensor(k) for k in weights.keys() if k.startswith(prefix)}
    assert state and set(state) == set(model.state_dict())
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)
