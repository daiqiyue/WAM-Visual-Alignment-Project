"""Audit the actual first-frame gate against each rollout's exact captured observations."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from v33.common import sha, write
from v100_native_relation_evaluation.audit import ah

from . import evaluate as e


SCORES = ('exterior', 'wrist', 'weakest')


def verify_scores(stored, reproduced):
    for key in ('instruction', 'reference_task', 'active'):
        assert stored[key] == reproduced[key], (key, stored, reproduced)
    np.testing.assert_allclose([stored[key] for key in SCORES], [reproduced[key] for key in SCORES],
                               rtol=0, atol=1e-6)


def run():
    estimator = e.gate.FirstObservationGate()
    legacy_plan = e.read(e.gate.reference.PLAN)
    legacy_input = {row['case']: row['observation'] for row in legacy_plan['starts']}
    archive = {row['case']: row for row in e.read(e.RECEIPT)['rows']}
    arms = {}

    def witness(arm, row, reference, field):
        case = row['case_id']
        folder, old = (Path(part['metadata']).parent for part in (row, reference))
        receipt = folder / 'joint_gate.json'
        stored = e.read(receipt)
        raw = folder / 'first_current_before_guard.npz'
        guard = e.read(folder / 'canonical_start_guard.json')
        with np.load(raw, allow_pickle=False) as data:
            observation = SimpleNamespace(instruction=str(data['instruction'].item()), image=data['image'],
                                          wrist_image=data['wrist_image'])
            pixel_hashes = dict(image_sha256=ah(observation.image), wrist_sha256=ah(observation.wrist_image),
                                proprio_sha256=ah(data['proprio']), instruction=observation.instruction)
        assert guard['passed'] and all(guard['actual'][key] == value for key, value in pixel_hashes.items())
        estimator.reset()
        verify_scores(stored, estimator.evaluate(observation))
        if case in arms:
            verify_scores(stored, arms[case])
        arms[case] = stored

        known = archive[case]
        for key in ('instruction', 'reference_task'):
            assert stored[key] == known[key]
        assert known['weakest'] == min(known['exterior'], known['wrist'])
        assert known['active'] == (known['weakest'] < estimator.threshold)
        if stored['active'] != known['active']:
            legacy = legacy_input[case]
            assert sha(legacy) == legacy_plan['sources'][legacy]
            with np.load(legacy, allow_pickle=False) as data:
                legacy_hashes = dict(image_sha256=ah(data['image']), wrist_sha256=ah(data['wrist_image']))
                estimator.reset()
                replayed_archive = estimator.evaluate(SimpleNamespace(instruction=str(data['instruction'].item()),
                                                   image=data['image'], wrist_image=data['wrist_image']))
            pixel_scores = dict(actual_hashes=pixel_hashes, archived_rgb_hashes=legacy_hashes,
                                same_pixel_bytes=all(pixel_hashes[k] == v for k, v in legacy_hashes.items()),
                                legacy_stored=known, legacy_recomputed=replayed_archive, archive_sha256=sha(legacy))
        else:
            pixel_scores = None

        active = bool(stored['active'])
        result = e.WITNESS(arm, row, reference, field if active else e.IdentityCue())
        if not active:
            np.testing.assert_array_equal(np.load(folder / 'actions.npy', allow_pickle=False),
                                          np.load(old / 'actions.npy', allow_pickle=False))
            assert result['success'] == bool(reference['success'])
        drift = {view: stored[view] - known[view] for view in SCORES}
        return dict(**result, gate_active=active, archived_gate_active=known['active'], score_delta=drift,
                    gate_sha256=sha(receipt), first_capture_sha256=sha(raw), decision_disagreement=pixel_scores,
                    observed_threshold_margin=float(stored['weakest'] - estimator.threshold))

    with patch.object(e, 'witness', witness):
        e.run('compare', scope='background')
    result = e.ROOT / 'verified_background.json'
    write(e.ROOT / 'background_audit_receipt.json', dict(source=str(Path(__file__)), source_sha256=sha(__file__),
          legacy_gate_plan_sha256=sha(e.gate.reference.PLAN), output_sha256=sha(result), paired_cases=len(arms),
          score_recompute_atol=1e-6, matching_observed_gate_decisions=True, optimizer_updates=0, new_rollouts=0))


if __name__ == '__main__':
    run()
