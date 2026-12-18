"""Measure geometry and actual action changes after rollout execution."""

from pathlib import Path

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.kinematic_camera_calibration import camera_truth, translation_control
from research_week_20261204.placement_pose_retrieval import live as reference

from . import control, matching


HERE = Path(__file__).resolve().parent
TRUTH = translation_control.HERE / 'truth_CPU_7589981/verified.json'


def run():
    physical = read(TRUTH)
    assert physical['lock'] == sha(camera_truth.LOCK) and physical['plus_training_inputs'] == physical['scored_rollouts'] == 0
    known = {r['case']: r for r in physical['rows']}
    assert len(known) == 60
    reference_lock = read(reference.LOCK)
    verified, results = [], {}
    for stage in ('clean', 'viewpoint'):
        summary = HERE / f'{stage}.json'
        experiment = read(summary)
        assert experiment['lock'] == sha(control.LOCK) and experiment['plus_training_inputs'] == 0
        rows = []
        for row in experiment['rows']:
            cid = row['case']
            truth = known[cid]
            assert truth['task'] == row['task']
            source, target = (np.asarray(truth[name]) for name in ('nominal_px', 'measured_px'))
            use = np.asarray(truth['visible'], dtype=bool)[1:]
            assert use.any()
            baseline = Path(reference_lock['refs'][cid]['retrieval'])
            anchor = read(baseline)
            native_actions = np.load(baseline.with_name('actions.npy'), allow_pickle=False)
            assert sha(baseline.with_name('actions.npy')) == anchor['assets']['actions.npy']
            data = {}
            for name, candidate in row['candidate'].items():
                receipt = Path(candidate['receipt'])
                evidence = read(receipt)
                assert evidence['first']['post_warmup_simulator_state_sha256'] == truth['physics']
                assert evidence['decision'] == candidate['decision'] and sha(receipt.with_name('actions.npy')) == evidence['assets']['actions.npy']
                measured = matching.transform(source[1:][use], np.asarray(candidate['decision']['matrix']))
                actions = np.load(receipt.with_name('actions.npy'), allow_pickle=False)
                assert min(len(actions), len(native_actions)) >= 8
                data[name] = dict(applied=candidate['decision']['applied'], reason=candidate['decision']['reason'],
                                  success=row[name], object_px=float(np.linalg.norm(measured - target[1:][use], axis=1).mean()),
                                  mean_first_packet_xyz_change=float(np.linalg.norm(actions[:8, :3] - native_actions[:8, :3], axis=1).mean()))
            fixed = float(np.linalg.norm(source[1:][use] - target[1:][use], axis=1).mean())
            rows.append(dict(case=cid, stage=stage, task=row['task'], retrieval=row['retrieval'], fixed_object_px=fixed, candidates=data))
        assert len(rows) == experiment['cases']
        verified.extend(rows)
        summary_by_variant = {}
        for variant in experiment['variants']:
            readings = [row['candidates'][variant] for row in rows]
            applied = [r for r in readings if r['applied']]
            reasons = sorted({r['reason'] for r in readings})
            summary_by_variant[variant] = dict(median_corrected_px=float(np.median([r['object_px'] for r in readings])),
                                               triggered=len(applied), median_first_packet_xyz_change=float(np.median([r['mean_first_packet_xyz_change'] for r in readings])),
                                               first_packet_changed=sum(r['mean_first_packet_xyz_change'] > 0 for r in readings),
                                               geometric_improvements=sum(r['object_px'] < case['fixed_object_px'] - 1e-6 for r, case in zip(readings, rows, strict=True)),
                                               geometric_regressions=sum(r['object_px'] > case['fixed_object_px'] + 1e-6 for r, case in zip(readings, rows, strict=True)),
                                               outcomes_by_reason={why: sum(r['reason'] == why for r in readings) for why in reasons})
        results[stage] = dict(cases=len(rows), median_uncorrected_px=float(np.median([r['fixed_object_px'] for r in rows])),
                              source=sha(summary), metrics=summary_by_variant)
    write(HERE / 'diagnostics.json', dict(geometry=sha(TRUTH), control=sha(control.LOCK), summary=results,
                                         rows=verified, new_policy_rollouts=0, plus_training_inputs=0))
    print(results)


if __name__ == '__main__':
    run()
