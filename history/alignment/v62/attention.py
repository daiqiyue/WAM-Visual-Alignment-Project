"""Frozen CLIP teacher's final-block CSA, ported from the pinned official SCLIP operator."""
import ast
from pathlib import Path
import torch
from torch.nn import functional as F
from v33.common import ROOT


def attention(layer, value, csa):
    batch, length, width = value.shape
    heads = layer.num_heads
    dimension = width // heads
    q, k, v = [project(value).reshape(batch, length, heads, dimension).transpose(1, 2)
               for project in [layer.q_proj, layer.k_proj, layer.v_proj]]
    scale = dimension ** -.5
    if csa:
        # Official code SUMS the two separately normalized correlations (row mass2).
        weights = (torch.softmax((q @ q.transpose(-1, -2)) * scale, dim=-1)
                   + torch.softmax((k @ k.transpose(-1, -2)) * scale, dim=-1))
    else:
        weights = torch.softmax((q * scale) @ k.transpose(-1, -2), dim=-1)
    result = layer.out_proj((weights @ v).transpose(1, 2).reshape(batch, length, width))
    return result, weights


def final_block(layer, prefix, csa):
    output, weights = attention(layer.self_attn, layer.layer_norm1(prefix), csa)
    value = prefix + output
    return value + layer.mlp(layer.layer_norm2(value)), weights


def official_reference(layer):
    source = ROOT / 'alignment/v61/foundation_audit/sclip_official/clip/model.py'
    tree = ast.parse(source.read_text())
    classes = [x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'VisionTransformer']
    assert len(classes) == 1
    nodes = [x for x in classes[0].body if isinstance(x, ast.FunctionDef) and x.name == 'custom_attn']
    assert len(nodes) == 1 and not nodes[0].decorator_list
    namespace = dict(torch=torch, F=F)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    width = layer.embed_dim
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6200)
        reference = torch.nn.MultiheadAttention(width, layer.num_heads, dropout=0.)
    with torch.no_grad():
        reference.in_proj_weight.copy_(torch.cat([p.weight for p in [layer.q_proj, layer.k_proj, layer.v_proj]]))
        reference.in_proj_bias.copy_(torch.cat([p.bias for p in [layer.q_proj, layer.k_proj, layer.v_proj]]))
        reference.out_proj.load_state_dict(layer.out_proj.state_dict(), strict=True)
    reference.eval().requires_grad_(False)
    return namespace['custom_attn'], reference
