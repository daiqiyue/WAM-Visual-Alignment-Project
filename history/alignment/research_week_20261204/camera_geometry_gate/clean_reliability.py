"""Check whether the frozen camera score tracks clean localization error."""

import numpy as np
from scipy.stats import rankdata

from .qualify import HERE, read, sha, write


def centered_ranks(rows):
    axes = np.asarray([[row['score'], row['joint_localization_error_cm']] for row in rows])
    ranked = rankdata(axes, axis=0)
    return ranked - ranked.mean(axis=0)


def rank_association(rows):
    pooled = float(np.corrcoef(centered_ranks(rows).T)[0, 1])
    parts = [centered_ranks([row for row in rows if row['task'] == task]) for task in range(10)]
    moments = np.asarray([(x @ y, x @ x, y @ y) for x, y in (part.T for part in parts)])
    numerator, left, right = moments.sum(axis=0)
    draws = np.random.default_rng(78).integers(0, 10, (20000, 10))
    cross, power_left, power_right = moments[draws].sum(axis=1).T
    samples = cross / np.sqrt(power_left * power_right)
    assert np.isfinite(samples).all()
    return dict(pooled_spearman=pooled, within_task_rank_correlation=float(numerator / np.sqrt(left * right)),
                within_task_descriptive_95_task_bootstrap=np.quantile(samples, [.025, .975]).tolist())


def main():
    readback = HERE / 'clean_readback.json'
    source = HERE / 'GPU_7585758/verified.json'
    lock = HERE / 'clean_qualification_lock.json'
    calibration, measurement = read(readback), read(source)
    assert sha(source) == calibration['evidence'] and measurement['lock'] == sha(lock)
    assert measurement['plus_rows'] == measurement['policy_rollouts'] == measurement['optimizer_updates'] == 0
    rows = [row for row in measurement['rows'] if row['split'] == 'validation']
    assert len(rows) == 70 and len({row['episode'] for row in rows}) == 70
    assert all(np.isfinite(row['score']) and np.isfinite(row['joint_localization_error_cm']) for row in rows)
    fixed_threshold = calibration['threshold']
    flagged = [row for row in rows if row['score'] > fixed_threshold]
    assert {row['episode'] for row in flagged} == set(calibration['clean_flags'])
    write(HERE / 'clean_reliability.json', dict(
        source=sha(source), clean_readback=sha(readback), n=len(rows), fixed_threshold=fixed_threshold,
        **rank_association(rows),
        original_threshold_flagged_clean=[{key: row[key] for key in ('episode', 'task', 'score', 'joint_localization_error_cm')}
                                          for row in flagged],
        all_clean_error_median_cm=float(np.median([row['joint_localization_error_cm'] for row in rows])),
        scope='Disjoint, original clean validation episodes only. The camera score and threshold stay frozen.',
    ))


if __name__ == '__main__':
    main()
