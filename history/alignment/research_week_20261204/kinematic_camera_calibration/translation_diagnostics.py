"""Separate flange readout errors from limits of a global image translation."""

from pathlib import Path
import sys

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from . import camera_truth, translation_control as control


def summarize(root):
    here = control.HERE
    truth_path = root / 'verified.json'
    truth = read(truth_path)
    assert truth['lock'] == sha(camera_truth.LOCK) and truth['plus_training_inputs'] == truth['scored_rollouts'] == 0
    indices = {r['case']: r for r in truth['rows']}
    historic = read(control.reference.PRIOR / 'independent_control.json')
    old = {row['case']: row for row in historic['rows']}
    paths = [here / f'translation_{category}.json' for category in ('clean', 'viewpoint')]
    source_cases = {}
    for path in paths:
        d = read(path)
        assert d['lock'] == sha(control.LOCK) and d['plus_training_inputs'] == 0
        for r in d['rows']:
            assert r['case'] not in source_cases
            source_cases[r['case']] = r
    assert set(source_cases) == set(indices) == set(old) and len(indices) == 60
    records = []
    for key, row in source_cases.items():
        independent = indices[key]
        executed = read(Path(row['receipt']))
        assert executed['case'] == key and executed['first']['post_warmup_simulator_state_sha256'] == independent['physics']
        expected, actual = (np.array(independent[k]) for k in ('nominal_px', 'measured_px'))
        decision = row['decision']
        np.testing.assert_allclose(expected[0], decision['expected_px'], atol=.001, rtol=0)
        visible = np.array(independent['visible'])
        scene = visible[1:]
        assert scene.any()
        anchor = actual[0] - expected[0]
        marker_error = np.linalg.norm(np.asarray(decision['predicted_px']) - actual[0]) if visible[0] else None
        raw = expected[1:][scene] - actual[1:][scene]
        used = np.asarray(decision['used_px'])
        first_steps = []
        for arm in ('retrieval', 'canonical'):
            previous = read(Path(old[key][arm]['receipt']))
            assert executed['first'] == previous['first']
            paths_by_arm = [Path(row['receipt']), Path(old[key][arm]['receipt'])]
            actions = [np.load(path.with_name('actions.npy'), allow_pickle=False)[:8] for path in paths_by_arm]
            first_steps.append(float(np.linalg.norm(actions[0][:, :3] - actions[1][:, :3], axis=1).mean()))
        records.append(dict(case=key, task=row['task'], category=independent['category'], success=row['success'],
                            baseline_success=row['retrieval'], canonical_success=old[key]['canonical']['success'],
                            flange_true_shift_px=anchor.tolist(), flange_detection_error_px=marker_error,
                            applied=decision['applied'], applied_shift_px=used.tolist(),
                            scene_error_original_px=float(np.linalg.norm(raw, axis=1).mean()),
                            scene_error_predicted_translation_px=float(np.linalg.norm(raw + used, axis=1).mean()),
                            scene_error_oracle_flange_translation_px=float(np.linalg.norm(raw + anchor, axis=1).mean()) if visible[0] else None,
                            first_packet_mean_xyz_change_vs_fixed=first_steps[0],
                            first_packet_mean_xyz_change_vs_canonical=first_steps[1]))
    metrics = ('flange_detection_error_px', 'scene_error_original_px', 'scene_error_predicted_translation_px',
               'scene_error_oracle_flange_translation_px', 'first_packet_mean_xyz_change_vs_fixed')
    summary = {}
    for category in ('Clean', 'Camera Viewpoints'):
        rows = [row for row in records if row['category'] == category]
        summary[category] = dict(n=len(rows), applied=sum(row['applied'] for row in rows),
                                 successes=sum(row['success'] for row in rows),
                                 wins_vs_canonical=[row['case'] for row in rows if row['success'] > row['canonical_success']],
                                 losses_vs_canonical=[row['case'] for row in rows if row['success'] < row['canonical_success']],
                                 median={name: float(np.median([row[name] for row in rows if row[name] is not None])) for name in metrics})
    write(here / 'translation_camera_diagnostics.json', dict(truth=sha(truth_path), cases=records, aggregate=summary,
                                                            training_inputs=0, new_scored_rollouts=0))
    for kind, value in summary.items():
        print(kind, value)


if __name__ == '__main__':
    summarize(Path(sys.argv[1]))
