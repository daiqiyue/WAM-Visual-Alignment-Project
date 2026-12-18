"""Detect ordered static texture changes using original clean camera observations."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from v33.common import digest, now, sha, write
from v227_clean_metric_geometry.depth import read
from v367_clean_static_background import atlas
from v368_clean_robust_background import fit as robust


BASE = Path(__file__).resolve().parent
ATLAS = robust.BASE / 'clean_external_atlas.npz'
PLAN = BASE / 'fit_plan.json'
BANK = BASE / 'signatures.npz'
AUDIT = BASE / 'calibration.json'
OFFSET = (2, 5, 9, 15)
STATIC_EDGE = 8
REVERSAL = 5
FLAT_EDGE = 4
NEW_EDGE = 22
MIN_PAIRS = 32
MARGIN = .02


def signatures(low, high, allowed):
    """Keep pairwise RGB relations that hold over the clean trimmed intervals."""
    assert low.shape == high.shape == (256, 256, 3) and allowed.shape == (256, 256)
    low, high = low.astype(np.int16), high.astype(np.int16)
    groups = []
    for d in OFFSET:
        for dy, dx in ((0, d), (d, 0)):
            left = (slice(0, 256 - dy), slice(0, 256 - dx))
            right = (slice(dy, 256), slice(dx, 256))
            both = (allowed[left] & allowed[right])[..., None]
            pos = both & (low[left] - high[right] >= STATIC_EDGE)
            neg = both & (low[right] - high[left] >= STATIC_EDGE)
            flat = both & (np.maximum(high[left] - low[right], high[right] - low[left]) <= FLAT_EDGE)
            supported = pos | neg | flat
            supported[1::2] = False
            supported[:, 1::2] = False
            row, col, channel = np.where(supported)
            sign = pos[row, col, channel].astype(np.int32) - neg[row, col, channel]
            cell = ((row + dy // 2) // 64) * 4 + (col + dx // 2) // 64
            f = (row * 256 + col) * 3 + channel
            g = ((row + dy) * 256 + col + dx) * 3 + channel
            groups.append(np.column_stack((f, g, sign, cell)).astype(np.int32))
    return np.concatenate(groups)


def evaluate(image, bank):
    assert image.shape == (256, 256, 3) and image.dtype == np.uint8
    index, neighbour, sign, cell = bank.T
    flat = image.reshape(-1).astype(np.int16)
    difference = flat[index] - flat[neighbour]
    reversed_order = np.where(sign == 0, np.abs(difference) >= NEW_EDGE, sign * difference <= -REVERSAL)
    eligible = np.bincount(cell, minlength=16)
    upset = np.bincount(cell[reversed_order], minlength=16)
    select = eligible >= MIN_PAIRS
    ratios = upset[select] / eligible[select]
    # Require the departure to recur in at least two spatial regions.
    score = float(np.partition(ratios, -2)[-2]) if len(ratios) >= 2 else 0.
    return score


def fixture():
    y, x = np.indices((256, 256))
    values = (45 + 17 * ((x // 7 + y // 11) % 5)).astype(np.uint8)
    clean = np.repeat(values[..., None], 3, axis=-1)
    bank = signatures(clean, clean, np.ones((256, 256), dtype=bool))
    assert evaluate(clean, bank) == evaluate(clean + 13, bank) == evaluate(clean // 2, bank) == 0.
    assert evaluate(240 - clean, bank) > .3
    assert evaluate(clean, bank[:0]) == 0.


def freeze():
    assert not PLAN.exists()
    cv2.setNumThreads(1)
    fixture()
    proof = read(robust.BASE / 'verified.json')
    assert proof['source_train_episodes'] == 308 and proof['plus_inputs'] == 0
    assert proof['artifact_sha256'] == sha(ATLAS)
    files = (Path(__file__), ATLAS, robust.BASE / 'verified.json', atlas.SPLIT, Path(atlas.__file__),
             BASE / 'FIT_CPU.sbatch')
    plan = dict(utc=now(), sources={str(f): sha(f) for f in files}, offsets=OFFSET, contrast=STATIC_EDGE,
                reversal=REVERSAL, flat_edge=FLAT_EDGE, new_edge=NEW_EDGE, minimum_pairs=MIN_PAIRS, margin=MARGIN,
                calibration='maximum second-largest cell score on original train frames plus fixed margin',
                decision='choose v119 for this episode at first observation only if calibrated score is exceeded',
                plus_inputs=0, optimizer_updates=0)
    plan['identity_sha256'] = digest(plan)
    write(PLAN, plan)
    print('TEXTURE_RANK_ROUTING_LOCKED', plan['identity_sha256'], flush=True)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    assert all(sha(f) == h for f, h in plan['sources'].items())
    return plan


def fit():
    cv2.setNumThreads(1)
    plan = checked()
    assert not BANK.exists() and not AUDIT.exists()
    with np.load(ATLAS, allow_pickle=False) as source:
        instructions = source['instructions']
        banks = [signatures(a, b, mask.astype(bool)) for a, b, mask in
                 zip(source['low'], source['high'], source['allowed'], strict=True)]
    assert len(set(instructions.tolist())) == len(banks) == 10
    root, train = atlas.episode_split('train')
    train_rows = defaultdict(list)
    for row in train:
        idx = row['task_index']
        assert instructions[idx] == row['instruction']
        scores = [evaluate(img, banks[idx]) for _, img in atlas.pristine_frames(root, row)]
        train_rows[idx].append(dict(episode=row['episode_index'], scores=scores, peak=max(scores)))
    threshold = np.asarray([min(1., max(e['peak'] for e in train_rows[i]) + MARGIN) for i in range(10)])
    np.savez_compressed(BANK, instructions=instructions, threshold=threshold, **{f'task_{i}': v for i, v in enumerate(banks)})

    vroot, valid = atlas.episode_split('validation')
    held = []
    for row in valid:
        idx = row['task_index']
        assert instructions[idx] == row['instruction']
        for frame, image in atlas.pristine_frames(vroot, row):
            s = evaluate(image, banks[idx])
            held.append(dict(episode=row['episode_index'], task=idx, frame=frame, score=s, triggered=bool(s > threshold[idx])))
    assert len(train) == 308 and len(valid) == 71 and len(held) == 639
    assert all(len(e['scores']) == 9 for v in train_rows.values() for e in v)
    assert not set(row['episode_index'] for row in train) & {x['episode'] for x in held}
    summary = dict(utc=now(), plan=plan['identity_sha256'], bank_sha256=sha(BANK), train_episodes=len(train),
                   train_windows=2772, held_episodes=len(valid), held_windows=len(held),
                   train_peaks=dict(train_rows), held=held, held_triggers=sum(r['triggered'] for r in held),
                   pair_counts=[len(b) for b in banks], thresholds=threshold.tolist(), plus_inputs=0, optimizer_updates=0)
    write(AUDIT, summary)
    print('TEXTURE_RANK_CLEAN_FIT', {k: v for k, v in summary.items() if k not in ('held', 'train_peaks')}, flush=True)


class Gate:
    def __init__(self):
        profile = read(AUDIT)
        assert profile['plan'] == checked()['identity_sha256'] and profile['bank_sha256'] == sha(BANK)
        with np.load(BANK, allow_pickle=False) as arrays:
            self.rules = {s: (float(arrays['threshold'][i]), arrays[f'task_{i}']) for i, s in enumerate(arrays['instructions'])}

    def decide(self, image, instruction):
        if instruction not in self.rules:
            return False, 0.
        threshold, bank = self.rules[instruction]
        score = evaluate(image, bank)
        return score > threshold, score


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('operation', choices=('freeze', 'fit'))
    {'freeze': freeze, 'fit': fit}[cli.parse_args().operation]()
