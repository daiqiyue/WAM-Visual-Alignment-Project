"""Inventory truthful target-hold labels from original clean demonstrations."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
LABELS = HERE.parents[1] / 'v318_original_grasp_events'
BANK = HERE.parent / 'scene_visual/bank_7557976'


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def contact_pairs(record):
    targets = {}
    for label in record['labels']:
        measured = label['current']
        start = label['contact_step']
        assert start - measured == label['lead'] and start + 2 < record['total_frames']
        row = targets.setdefault(label['target'], (set(), set()))
        row[0].add(start + 2)
        row[1].add(measured)
    for _, (positive, negative) in targets.items():
        assert not positive & negative
    return targets


def train_frames(record, tape, poses):
    assert len(tape) == len(poses) == record['total_frames'] and poses.shape[1] == 8
    closed = tape[:, 6] > 0
    opening = np.abs(poses[:, 6] - poses[:, 7])
    frames = []
    for target, (positive, negative) in contact_pairs(record).items():
        eligible = sorted(frame for frame in positive if frame >= 3 and closed[frame - 3:frame].all())
        for frame in eligible:
            frames.append(dict(target=target, frame=frame, class_name='held', opening_mm=1000 * float(opening[frame])))
        for frame in sorted(negative):
            if frame < 3 or not closed[frame - 3:frame].all():
                continue
            last = max((prior for prior in positive if prior < frame), default=None)
            uninterrupted = last is not None and bool(closed[last:frame].all())
            distance = min((abs(float(opening[frame] - opening[other])) for other in eligible), default=None)
            frames.append(dict(target=target, frame=frame, class_name='unheld', opening_mm=1000 * float(opening[frame]),
                               same_target_held_before=last is not None, uninterrupted_close_since=uninterrupted,
                               nearest_held_opening_mm=1000 * distance if distance is not None else None))
    return frames


def summarize(rows):
    totals = Counter(frame['class_name'] for r in rows for frame in r['frames'])
    held = [r for r in rows if any(f['class_name'] == 'held' for f in r['frames'])]
    unheld = [r for r in rows if any(f['class_name'] == 'unheld' for f in r['frames'])]
    interrupted = [r for r in unheld if any(f.get('uninterrupted_close_since') for f in r['frames'])]
    overlap = {}
    for width in (1, 2, 5):
        checked = [r for r in unheld if any(f.get('nearest_held_opening_mm') is not None and
                                            f['nearest_held_opening_mm'] <= width for f in r['frames'])]
        overlap[str(width)] = dict(episodes=len(checked), tasks=len({r['task'] for r in checked}))
    return dict(episodes=len(rows), frames=totals, held_episodes=len(held), unheld_episodes=len(unheld),
                unheld_tasks=len({r['task'] for r in unheld}), uninterrupted_close_loss_episodes=len(interrupted),
                same_episode_target_opening_overlap=overlap)


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    proof, plan = read(LABELS / 'verified.json'), read(LABELS / 'plan.json')
    assert proof['original_clean_only'] and proof['no_policy_updates']
    assert plan['original_clean_only'] and plan['holdout_not_opened'] and plan['stable_contact_steps'] == 3
    assert plan['physical_offset'] == 1
    sources = {str(path): digest(path) for path in (Path(__file__), LABELS / 'verified.json', LABELS / 'plan.json',
                                                   BANK.parent / 'export.py')}
    train, validation = [], []
    for task in range(10):
        labels, = LABELS.glob(f'CPU_*_t{task}/completed.json')
        assert digest(labels) == proof['sources'][str(labels)]
        folder = BANK / f'task_{task}'
        bank_path, bank_proof = folder / 'library.npz', folder / 'verified.json'
        receipt = read(bank_proof)
        assert digest(bank_path) == receipt['bank']
        sources.update({str(labels): digest(labels), str(bank_path): receipt['bank'], str(bank_proof): digest(bank_proof)})
        with np.load(bank_path, allow_pickle=False) as archive:
            for record in read(labels)['rows']:
                episode = record['episode']
                if record['split'] == 'train':
                    assert episode in receipt['train_ids'] and episode not in receipt['val_ids']
                    frames = train_frames(record, archive[f'e{episode}_cmd'], archive[f'e{episode}_pose'])
                    train.append(dict(task=task, episode=episode, raw_demo=record['raw_demo'], frames=frames))
                else:
                    assert record['split'] == 'validation'
                    pairs = contact_pairs(record)
                    validation.append(dict(task=task, episode=episode, targets=len(pairs),
                                           held=sum(len(pos) for pos, _ in pairs.values()),
                                           unheld=sum(len(neg) for _, neg in pairs.values())))
    assert len({row['episode'] for row in train}) == len(train) == 308
    assert len({row['episode'] for row in validation}) == len(validation) == 71
    assert not {row['episode'] for row in train} & {row['episode'] for row in validation}
    out = HERE / f"grasp_alignment_coverage_CPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    result = dict(sources=sources, train=summarize(train), training_records=train,
                  validation=dict(episodes=len(validation), label_bearing=sum(r['targets'] > 0 for r in validation),
                                  closed_command_support='requires original validation command readback', records=validation),
                  training_scope='Original clean data only. A closed check uses three preceding commands. '
                                 'Positive is the final frame of the verified first three bilateral-contact states. '
                                 'Negative is a preregistered earlier frame with no bilateral target contact.',
                  new_optimizer_updates=0, new_rollouts=0, plus_training_inputs=0)
    with (out / 'verified.json').open('x') as handle:
        json.dump(result, handle, indent=2)
    print('Original clean target-hold coverage', result['train'], flush=True)


if __name__ == '__main__':
    main()
