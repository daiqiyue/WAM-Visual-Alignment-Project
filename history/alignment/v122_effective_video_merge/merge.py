"""Merge effective video LoRA updates at the original rank, keeping the actor fixed."""

from collections import defaultdict
import math

import torch

from v114_dino_spatial_relation.audit_adapter_drift import group, product_inner


VIDEO = 'backbone_interface.extractor.transformer.'
ALPHAS = (0.125, 0.25, 0.5)


def square_norm(a, b):
    return max(0.0, product_inner(a,b,a,b))


def square_difference(a, b, x, y):
    return max(0.0, square_norm(a,b) + square_norm(x,y) - 2*product_inner(a,b,x,y))


def effective_interpolation(a0, b0, a1, b1, alpha):
    """Exact rank <= 2r representation of (1-alpha) B0 A0 + alpha B1 A1."""
    rank = a0.shape[0]
    assert a1.shape == a0.shape and b1.shape == b0.shape and b0.shape[1] == rank
    assert a0.shape[1] >= 2*rank and b0.shape[0] >= 2*rank and 0 < alpha < 1
    stacked_a = torch.cat((a0,a1),dim=0)
    stacked_b = torch.cat(((1-alpha)*b0,alpha*b1),dim=1)
    return stacked_a, stacked_b


def compress(a, b, rank):
    """Truncated SVD in a small orthogonal basis. Never form the dense video matrix."""
    qb, rb = torch.linalg.qr(b, mode='reduced')
    qa, ra = torch.linalg.qr(a.T, mode='reduced')
    left, singular, right = torch.linalg.svd(rb @ ra.T, full_matrices=False)
    scales = singular[:rank].sqrt()
    new_b = (qb @ left[:,:rank]) * scales[None,:]
    new_a = scales[:,None] * (right[:rank] @ qa.T)
    return new_a, new_b, float(singular[rank:].square().sum())


def build(native, aligned, alpha):
    assert native.keys() == aligned.keys() and 0 < alpha < 1
    result = dict(native)
    rows = defaultdict(list)
    used = set()
    for name in sorted(native):
        if not name.startswith(VIDEO) or not name.endswith('.lora_A'):
            continue
        paired = name.removesuffix('.lora_A') + '.lora_B'
        a0,b0,a1,b1 = [t.double() for t in (native[name],native[paired],aligned[name],aligned[paired])]
        a,b = effective_interpolation(a0,b0,a1,b1,alpha)
        new_a,new_b,discarded = compress(a,b,a0.shape[0])
        # Validate the discarded singular-value energy against the original product.
        assert math.isclose(square_difference(a,b,new_a,new_b), discarded, rel_tol=1e-7, abs_tol=1e-9)
        result[name], result[paired] = new_a.float(),new_b.float()
        assert result[name].shape == native[name].shape and result[paired].shape == native[paired].shape
        used.update((name,paired))
        lerp_a,lerp_b = torch.lerp(a0,a1,alpha),torch.lerp(b0,b1,alpha)
        rows[group(name)].append(dict(
            combined_squared=square_norm(a,b),
            native_squared=square_norm(a0,b0),
            discarded_squared=discarded,
            compressed_FP32_error_squared=square_difference(a,b,result[name].double(),result[paired].double()),
            factor_lerp_error_squared=square_difference(a,b,lerp_a,lerp_b),
            source_spacing_squared=square_difference(a0,b0,a1,b1),
            merged_change_squared=square_difference(a0,b0,result[name].double(),result[paired].double()),
        ))
    assert used == {n for n in native if n.startswith(VIDEO)}
    preserved = set(native)-used
    assert preserved and all(result[n] is native[n] for n in preserved)
    summary = {}
    for name, items in rows.items():
        values = {key:sum(x[key] for x in items) for key in items[0]}
        denominator = values['combined_squared']
        assert denominator > 0 and values['source_spacing_squared'] > 0
        summary[name] = dict(modules=len(items),
            relative_FP32_merge_error=math.sqrt(values['compressed_FP32_error_squared']/denominator),
            relative_factor_lerp_error=math.sqrt(values['factor_lerp_error_squared']/denominator),
            retained_energy_fraction=1-values['discarded_squared']/denominator,
            step_fraction_of_endpoint_spacing=math.sqrt(values['merged_change_squared']/values['source_spacing_squared']))
    return result, dict(groups=summary, merged_video_tensors=len(used), preserved_actor_tensors=len(preserved))
