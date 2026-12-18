"""Screen a posterior-spread reliability score using original clean data only."""

import numpy as np

from .clean_reliability import rank_association
from .qualify import HERE, read, sha, write


POSTERIOR = HERE.parent / 'grasp_aware_retrieval/uncertainty_7573438'
QUALIFICATION = HERE / 'GPU_7585758/verified.json'


def radius(trace, scale):
    variances = np.asarray(trace, dtype=float)
    assert np.isfinite(variances).all() and (variances >= 0).all() and (variances > 0).any()
    return float(100 * np.sqrt(scale * variances[variances > 0].mean()))


def main():
    receipt = POSTERIOR / 'verified.json'
    training, validation = POSTERIOR / 'crossfit.json', POSTERIOR / 'validation_trace.json'
    manifest = read(receipt)
    for path in (training, validation):
        assert manifest['assets'][str(path)] == sha(path)
    prior = read(HERE / 'clean_reliability.json')
    assert prior['source'] == sha(QUALIFICATION)
    clean = read(QUALIFICATION)['rows']
    original_train = {row['episode']: row['task'] for row in clean if row['split'] == 'train'}
    crossfit = read(training)
    assert len(crossfit) == 308 and {row['episode']: row['task'] for row in crossfit} == original_train
    scale = manifest['scale']
    assert scale > 0
    threshold = float(np.quantile([radius(row['trace'], scale) for row in crossfit], .99, method='higher'))
    heldout = read(validation)
    rows = []
    for row in clean:
        if row['split'] != 'validation':
            continue
        raw = heldout[str(row['episode'])]
        assert raw['task'] == row['task']
        rows.append(dict(row, score=radius(raw['trace'], scale)))
    assert len(rows) == len(heldout) == prior['n'] == 70
    flagged = [{key: row[key] for key in ('episode', 'task', 'score', 'joint_localization_error_cm')}
               for row in rows if row['score'] > threshold]
    write(HERE / 'posterior_reliability.json', dict(
        source=sha(receipt), qualification=sha(QUALIFICATION), ranked_validation_episodes=len(rows),
        training_episodes=len(crossfit), threshold_cm_from_crossfit_training=threshold, flagged_clean=flagged,
        **rank_association(rows),
        scope='Same frozen scene posterior on original clean episodes. The score estimates planar RMS spread; '
              'the target is measured mean 3D localization error. No policy selection or OOD calibration.',
    ))


if __name__ == '__main__':
    main()
