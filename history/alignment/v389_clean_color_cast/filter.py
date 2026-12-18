"""Estimate a coherent chromatic offset from known stationary image anchors."""

import numpy as np


TILES = 4
MIN_TILE_PIXELS = 96
MIN_TILES = 4
MAX_CORRECTION = 16.0


def chroma(values):
    return values - values.mean(axis=-1, keepdims=True)


def anchors(low, high, allowed):
    center = (low.astype(np.float32) + high) / 2
    rows, cols = np.nonzero(allowed & (center.min(-1) >= 8) & (center.max(-1) <= 247))
    tag = (rows // 64) * TILES + cols // 64
    result = []
    for tile in range(TILES**2):
        keep = tag == tile
        if np.count_nonzero(keep) >= MIN_TILE_PIXELS:
            r, c = rows[keep], cols[keep]
            result.append((r, c, chroma(center[r, c])))
    return tuple(result)


def estimate(image, sites):
    assert image.shape == (256, 256, 3) and image.dtype == np.uint8
    votes = []
    for rows, cols, target in sites:
        raw = image[rows, cols].astype(np.float32)
        keep = (raw.min(-1) >= 8) & (raw.max(-1) <= 247)
        if np.count_nonzero(keep) >= max(MIN_TILE_PIXELS, len(raw) // 2):
            votes.append(chroma(np.median(chroma(raw[keep]) - target[keep], axis=0)))
    count = len(votes)
    if count < MIN_TILES:
        return 0.0, None, count, 0
    votes = np.stack(votes)
    direction = chroma(np.median(votes, axis=0))
    peak = float(np.max(np.abs(direction)))
    old = np.linalg.norm(votes, axis=1)
    new = np.linalg.norm(votes - direction, axis=1)
    close = np.max(np.abs(votes - direction), axis=1) <= max(2.0, .35 * peak)
    support = int(np.count_nonzero(close & (new <= .75 * old)))
    if support < (3 * count + 3) // 4:
        return 0.0, None, count, support
    return peak, direction, count, support


def apply_cast(image, desired):
    raw = image.astype(np.int16)
    # All three shifts share a saturation scale. Round with an integer channel sum of zero.
    limit = np.where(desired >= 0, 255 - raw, raw)
    mix = np.minimum(1.0, (limit / np.maximum(np.abs(desired), 1e-8)).min(-1))
    requested = mix[..., None] * desired
    shift = np.rint(requested).astype(np.int16)
    error = (requested - shift) * (-shift.sum(-1, keepdims=True))
    choice = error.argmax(-1)[..., None]
    old = np.take_along_axis(shift, choice, axis=-1)
    np.put_along_axis(shift, choice, old - shift.sum(-1, keepdims=True), axis=-1)
    changed = int(np.count_nonzero(shift.any(-1)))
    return (raw + shift).astype(np.uint8), changed


def correct(image, sites, maximum):
    peak, direction, count, support = estimate(image, sites)
    threshold = max(3.0, float(maximum) + 2.0)
    active = direction is not None and peak > threshold
    trace = dict(score=[peak, threshold, count, support], active=[active], pixels=0)
    if not active:
        return image, trace
    strength = min(MAX_CORRECTION, peak - threshold)
    result, trace['pixels'] = apply_cast(image, -direction * (strength / peak))
    return (result if trace['pixels'] else image), trace


def fixture():
    clean = np.tile(np.array([102, 111, 120], dtype=np.uint8), (256, 256, 1))
    sites = anchors(clean, clean, np.ones((256, 256), dtype=bool))
    assert len(sites) == TILES**2
    assert correct(clean, sites, 0)[0] is clean
    cast = (clean.astype(np.int16) + [14, -4, -10]).astype(np.uint8)
    corrected, trace = correct(cast, sites, 0)
    assert trace['score'][-2:] == [16, 16] and trace['pixels'] == 256**2
    assert np.max(np.abs(corrected.astype(int) - clean)) <= 3
    mixed = cast.copy()
    mixed[128:] = (clean[128:].astype(np.int16) - [14, -4, -10]).astype(np.uint8)
    assert correct(mixed, sites, 0)[0] is mixed
    rng = np.random.default_rng(389)
    rgb = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    for _ in range(12):
        desired = chroma(rng.uniform(-16.0, 16.0, 3))
        updated, _ = apply_cast(rgb, desired)
        assert np.array_equal(updated.sum(-1), rgb.sum(-1))
        assert np.max(np.abs(updated.astype(float) - rgb)) <= np.ceil(abs(desired).max())
