"""Frozen, task- and camera-matched retrieval over original clean demonstrations."""

import numpy as np


SIDE = 14
ALPHA = 0.25


def encoder(path):
    import torch
    from torch.nn import functional as F
    from transformers import DINOv3ViTModel

    model, loading = DINOv3ViTModel.from_pretrained(
        str(path), local_files_only=True, output_loading_info=True)
    assert all(not loading.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))
    model.eval().requires_grad_(False).cuda()

    @torch.inference_mode()
    def encode(observation):
        images = np.stack((observation.image, observation.wrist_image))
        assert images.shape == (2, 256, 256, 3) and images.dtype == np.uint8
        rgb = torch.from_numpy(images).permute(0, 3, 1, 2).cuda().float() / 255
        rgb = F.interpolate(rgb, (448, 448), mode='bilinear', align_corners=False)
        mean = rgb.new_tensor([.485, .456, .406])[None, :, None, None]
        std = rgb.new_tensor([.229, .224, .225])[None, :, None, None]
        patches = model(pixel_values=(rgb - mean) / std).last_hidden_state[:, 1 + model.config.num_register_tokens:]
        assert patches.shape == (2, 784, 768)
        pooled = F.interpolate(patches.transpose(1, 2).reshape(2, 768, 28, 28), (SIDE, SIDE), mode='area')
        grid = F.layer_norm(pooled.flatten(2).transpose(1, 2), (768,))
        result = F.normalize(grid - grid.mean(dim=1, keepdim=True), dim=-1)
        assert torch.isfinite(result).all()
        return result

    return encode


def select(query, reference, shifted=False):
    import torch

    views, patches, width = query.shape
    assert (views, patches) == (2, SIDE**2)
    assert reference.ndim == 4 and reference.shape[1:] == (views, patches, width)
    if shifted:
        query = query.reshape(views, SIDE, SIDE, width).roll((SIDE // 2, SIDE // 2), dims=(1, 2)).reshape_as(query)
    similarities = torch.einsum('vpw,nvpw->nvp', query, reference)
    scores, examples = similarities.flatten(1).max(dim=0)
    return examples, scores


def mix(memories, references, selection, positions):
    import torch

    assert references.ndim == 4 and references.shape[0] == len(memories)
    assert references.shape[2] == len(positions)
    assert selection.shape == positions.shape
    gather = torch.arange(len(positions), device=selection.device)
    result = []
    for native, candidates in zip(memories, references, strict=True):
        selected = candidates[selection, gather]
        current = native[0, positions].float()
        changed = native.clone()
        changed[0, positions] = torch.lerp(current, selected.float(), ALPHA).to(native.dtype)
        result.append(changed)
    return result


def fixture():
    import torch

    query = torch.zeros(2, SIDE**2, 2)
    row = torch.arange(SIDE**2) // SIDE
    query[:, row < SIDE // 2, 0] = 1
    query[:, row >= SIDE // 2, 1] = 1
    refs = torch.stack((query, query.flip(-1)))
    native, similarity = select(query, refs)
    shifted, shifted_similarity = select(query, refs, shifted=True)
    assert (native == 0).all() and (shifted == 1).all()
    assert (similarity == 1).all() and (shifted_similarity == 1).all()
    source = [torch.arange(16, dtype=torch.bfloat16).reshape(1, 8, 2)]
    positions = torch.tensor([0, 2, 4, 6])
    values = torch.stack((torch.zeros(4, 2), torch.full((4, 2), 4.)))[None]
    out = mix(source, values, torch.tensor([0, 1, 0, 1]), positions)[0]
    torch.testing.assert_close(out[0, positions].float(), torch.lerp(source[0][0, positions].float(), values[0, [0, 1, 0, 1], range(4)], ALPHA))
    assert torch.equal(out[:, 1::2], source[0][:, 1::2])
