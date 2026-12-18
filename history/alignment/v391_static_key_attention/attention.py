"""Use original-clean static image support to downweight selected external video keys."""

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from v33.common import sha
from v390_directional_camera_attention import attention as original
from v389_clean_color_cast import screen as color


ARM = 'static_external_keys'
BLOCKS = original.BLOCKS
FRACTIONS = (0.25, 0.50, 0.80)
ATLAS = color.ATLAS
ATLAS_RECEIPT = Path(ATLAS).with_name('verified.json')


def support(mask):
    assert mask.shape == (256, 256) and mask.dtype == np.bool_
    resized = cv2.resize(mask.astype(np.float32), (224, 224), interpolation=cv2.INTER_AREA)
    area = resized.reshape(14, 16, 14, 16).mean((1, 3)).flatten()
    return np.where(area >= .50, area, 0).astype(np.float32)


@lru_cache(maxsize=1)
def bank():
    receipt = color.read(ATLAS_RECEIPT)
    assert receipt['artifact_sha256'] == sha(ATLAS) and receipt['source_train_episodes'] == 308
    assert receipt['plus_inputs'] == receipt['optimizer_updates'] == 0
    with np.load(ATLAS, allow_pickle=False) as data:
        bank = {text: support(mask) for text, mask in zip(data['instructions'].tolist(), data['allowed'], strict=True)}
    assert len(bank) == 10 and all(0 < np.count_nonzero(x) < len(x) for x in bank.values())
    return bank


def layout(device):
    indices = torch.arange(784, device=device).reshape(2, 14, 2, 14)
    return indices[0].flatten(), indices[0, :, 0, :].flatten()


def bias_from_weights(query, key, fraction, dtype, weights):
    weights = torch.as_tensor(weights, device=query.device)
    values = torch.log1p(-fraction * weights).to(dtype)
    bias = torch.zeros((784, 784), device=query.device, dtype=dtype)
    bias[query[:, None], key[None, :]] = values
    return bias[None, None]


@contextmanager
def attenuate(transformer, instruction, fraction, trace=None):
    weights = bank().get(instruction) if fraction else None
    if weights is None:
        yield
        return

    def bias(query, keys, fraction, dtype):
        return bias_from_weights(query, keys, fraction, dtype, weights)

    with patch.multiple(original, layout=layout, bias_from_layout=bias, FRACTIONS=FRACTIONS):
        with original.attenuate(transformer, fraction, trace):
            yield


def fixture():
    mask = np.zeros((256, 256), dtype=bool)
    mask[:21, :21] = True
    weights = support(mask)
    assert np.count_nonzero(weights) == 1 and weights[0] == 1
    query, key = layout('cpu')
    assert query.tolist() == list(range(392)) and key.tolist() == list(original.layout('cpu')[1][:196])
    bias = bias_from_weights(query, key, .5, torch.float32, weights)
    assert torch.count_nonzero(bias) == 392
    assert torch.all(bias[0, 0, :392, 0] < 0) and not torch.any(bias[0, 0, 392:])
    assert not torch.any(bias[0, 0, :, 1:])
