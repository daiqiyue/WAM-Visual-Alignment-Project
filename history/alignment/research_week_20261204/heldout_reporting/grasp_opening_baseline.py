"""Fit an aperture-only baseline for the verified clean grasp labels."""

from collections import Counter
from pathlib import Path
import json
import math

from . import grasp_alignment_coverage as coverage


HERE = Path(__file__).resolve().parent
TRAIN = HERE / 'grasp_alignment_coverage_CPU_7599373/verified.json'
VALIDATION = HERE / 'grasp_alignment_validation_CPU_7599474/verified.json'
OUT = HERE / 'grasp_opening_baseline.json'
CLASSES = ('held', 'unheld')


def samples(records):
    rows = []
    for episode in records:
        counts = Counter(frame['class_name'] for frame in episode['frames'])
        for frame in episode['frames']:
            weight = 1 / counts[frame['class_name']]
            assert math.isfinite(frame['opening_mm'])
            rows.append(dict(frame, episode=episode['episode'], task=episode['task'], weight=weight))
    return rows


def metric(rows, threshold):
    output = {}
    for cls in CLASSES:
        selected = [row for row in rows if row['class_name'] == cls]
        correct = [row for row in selected if (row['opening_mm'] >= threshold) == (cls == 'held')]
        output[cls] = dict(frames=len(selected), independent_episodes=len({r['episode'] for r in selected}),
                           correct_frames=len(correct), rate=sum(r['weight'] for r in correct) /
                           sum(r['weight'] for r in selected) if selected else None)
    rates = [output[cls]['rate'] for cls in CLASSES]
    output['balanced_accuracy'] = sum(rates) / 2 if all(rate is not None for rate in rates) else None
    return output


def main():
    train, validation = coverage.read(TRAIN), coverage.read(VALIDATION)
    assert validation['train_coverage'] == coverage.digest(TRAIN)
    assert train['plus_training_inputs'] == validation['plus_training_inputs'] == 0
    training = samples(train['training_records'])
    testing = samples(validation['validation_records'])
    assert not {row['episode'] for row in training} & {row['episode'] for row in testing}
    widths = sorted({row['opening_mm'] for row in training})
    # Equality predicts held. Adjacent midpoints cover all distinct predictions.
    thresholds = [widths[0] - 1] + [(a + b) / 2 for a, b in zip(widths, widths[1:])] + [widths[-1] + 1]
    threshold = min(thresholds, key=lambda value: (-metric(training, value)['balanced_accuracy'], value))
    reported = metric(testing, threshold)
    hard = [r for r in testing if r['class_name'] == 'unheld' and r.get('uninterrupted_close_since')]
    output = dict(sources={str(path): coverage.digest(path) for path in (TRAIN, VALIDATION, Path(__file__))},
                  threshold_mm=threshold, training=metric(training, threshold), validation=reported,
                  validation_uninterrupted_close_negatives=dict(frames=len(hard), episodes=len({r['episode'] for r in hard}),
                                                                predicted_unheld=sum(r['opening_mm'] < threshold for r in hard)),
                  plus_training_inputs=0, scored_rollouts=0,
                  metric='Train-only aperture threshold maximizing class-balanced correctness with equal episode weight per class')
    with OUT.open('x') as handle:
        json.dump(output, handle, indent=2)
    print('Clean aperture threshold', threshold, 'validation', reported, flush=True)


if __name__ == '__main__':
    main()
