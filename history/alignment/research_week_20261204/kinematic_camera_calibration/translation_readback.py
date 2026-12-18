"""Characterize a lower-variance flange-only correction on exposed readout data."""

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from . import sweep, visual


def run(source):
    readout = read(source / 'verified.json')
    assert readout['lock'] == sha(visual.LOCK) and not readout['gate_passed']
    audit = read(source / 'paired_visual_readback.json')
    assert audit['source'] == sha(source / 'verified.json')
    partition = read(sweep.prior.MANIFEST)['tasks']
    cameras = read(sweep.CALIBRATION)['camera_calibration']
    scenes = {}
    for key in partition:
        root = sweep.prior.LIBRARY / f'task_{key}'
        targets = root / 'validation_labels.json'
        assert sha(targets) == read(root / 'verified.json')['labels']
        scenes[int(key)] = read(targets)
    observations = defaultdict(dict)
    for row in readout['per_landmark']:
        if row['landmark'] == 'flange':
            key = row['task'], row['episode'], row['condition']
            assert row['frame'] not in observations[key]
            observations[key][row['frame']] = row

    assert len(observations) == 210 and all(0 in history for history in observations.values())
    thresholds, cases = {}, []
    for horizon in (0, 16, 32):
        displacement = {}
        for (task, episode, sample), history in observations.items():
            based = observations[task, episode, 'clean']
            matches = sorted(frame for frame in history.keys() & based.keys() if frame <= horizon)
            displacement[task, episode, sample] = np.median([np.asarray(history[frame]['estimate_xy']) - based[frame]['true_xy']
                                                              for frame in matches], axis=0)
        threshold = float(np.quantile([np.linalg.norm(value) for key, value in displacement.items() if key[2] == 'clean'], .95))
        thresholds[str(horizon)] = threshold
        for (task, episode, condition), shift in displacement.items():
            scene = np.asarray(scenes[task][str(episode)])
            camera = cameras[partition[str(task)]['instruction']]['geometry']['external']
            nominal, depth = sweep.project(camera, scene, sweep.CHANGES['identity'])
            prior = 128. - nominal
            target = visual.transformed(prior, visual.WARP[condition])
            visible = sweep.in_frame(target, depth)
            assert visible.any()
            eligible = bool(np.linalg.norm(shift) > threshold)
            raw = prior[visible] - target[visible]
            cases.append(dict(task=task, episode=episode, condition=condition, horizon=horizon,
                              triggered=eligible, offset_px=shift.tolist(),
                              nominal=float(np.linalg.norm(raw, axis=1).mean()),
                              translation=float(np.linalg.norm(raw + shift, axis=1).mean()),
                              threshold_translation=float(np.linalg.norm(raw + (shift if eligible else 0.), axis=1).mean())))
    metrics = []
    for horizon in (0, 16, 32):
        for condition in visual.WARP:
            rows = [item for item in cases if item['condition'] == condition and item['horizon'] == horizon]
            assert len(rows) == 70
            metrics.append(dict(condition=condition, horizon=horizon, triggered=sum(row['triggered'] for row in rows),
                                median_px={key: float(np.median([row[key] for row in rows]))
                                           for key in ('nominal', 'translation', 'threshold_translation')}))
    write(source / 'flange_translation_readback.json', dict(readout=sha(source / 'verified.json'),
                                                              paired_readback=sha(source / 'paired_visual_readback.json'),
                                                              thresholds_px_on_same_clean_split=thresholds, metrics=metrics,
                                                              rows=cases, post_hoc=True, new_training_inputs=0, new_rollouts=0))
    for row in metrics:
        print(row)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
