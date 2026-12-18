"""Compare clean grip-offset baselines with episode-disjoint predictions."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.relative_placement_alignment.fit import apply, fit_ridge
from .clean_early_labels import LEADS, PLAN


def episode_folds(rows):
    tasks = defaultdict(set)
    for row in rows:
        tasks[row['task']].add(row['episode'])
    return {episode: rank % 5 for episodes in tasks.values()
            for rank, episode in enumerate(sorted(episodes, key=lambda i: sha256(f'carry:{i}'.encode()).digest()))}


def role(row):
    return (row['task'], *row['goal'])


def state(row, roles):
    pose = np.asarray(row['pose'])
    orientation = Rotation.from_rotvec(pose[3:6]).as_matrix()
    return np.r_[pose[:3], orientation[:, :2].ravel(), pose[6:8], np.equal(roles, role(row)).all(axis=1)]


def evaluate(path):
    proof = read(path)
    assert proof['plan'] == sha(PLAN) and proof['new_policy_rollouts'] == proof['plus_training_inputs'] == 0
    assert proof['train_episodes'] == 308
    labels = []
    for source, digest in proof['files'].items():
        assert sha(Path(source)) == digest
        labels.extend(read(Path(source))['rows'])
    assert len(labels) == len({(r['episode'], r['opening'], r['frame'], role(r)) for r in labels})
    folds = episode_folds(labels)
    rows = []
    skipped = defaultdict(int)
    for lead in LEADS:
        point_rows = [r for r in labels if r['lead'] == lead]
        for fold in range(5):
            source = defaultdict(list)
            for r in point_rows:
                if folds[r['episode']] != fold:
                    source[role(r)].append(r)
            priors = {key: np.median([r['hand_relative'] for r in examples], axis=0)
                      for key, examples in source.items() if len({r['episode'] for r in examples}) >= 3}
            if not priors:
                skipped[lead] += sum(folds[r['episode']] == fold for r in point_rows)
                continue
            roles = np.asarray(sorted(priors), dtype=str)
            train = [r for key in priors for r in source[key]]
            x = np.stack([state(r, roles) for r in train])
            y = np.stack([np.asarray(r['hand_relative']) - priors[role(r)] for r in train])
            model = fit_ridge(x, y, 0.1)
            for r in point_rows:
                if folds[r['episode']] != fold:
                    continue
                if role(r) not in priors:
                    skipped[lead] += 1
                    continue
                truth = np.asarray(r['hand_relative'])
                nominal = priors[role(r)]
                prediction = nominal + apply(model, state(r, roles))
                error_cm = {name: float(100.0 * np.linalg.norm(value - truth))
                            for name, value in (('wrist_center', np.zeros(3)), ('role_median', nominal),
                                                ('role_median_plus_proprio', prediction))}
                rows.append(dict(lead=lead, episode=r['episode'], frame=r['frame'], role=role(r), fold=fold,
                                 error_cm=error_cm))
    summary = {}
    for lead in LEADS:
        selected = [r for r in rows if r['lead'] == lead]
        assert len(selected) + skipped[lead] == proof['by_lead'][str(lead)]['labeled_frames']
        names = ('wrist_center', 'role_median', 'role_median_plus_proprio')
        by_episode = defaultdict(list)
        for r in selected:
            by_episode[r['episode']].append(r)
        errors = {name: mean(mean(r['error_cm'][name] for r in ep) for ep in by_episode.values())
                  for name in names} if by_episode else None
        summary[str(lead)] = dict(frames=len(selected), episodes=len(by_episode), skipped=skipped[lead], mean_cm=errors)
    output = path.with_name('clean_out_of_fold_readout.json')
    assert not output.exists()
    write(output, dict(label_source=sha(path), analysis=sha(Path(__file__)), fold_by_episode=folds,
                       fixed_penalty=0.1, summary=summary, rows=rows, plus_training_inputs=0,
                       new_policy_rollouts=0, independent_validation_used=False))
    print(summary, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('proof', type=Path)
    evaluate(cli.parse_args().proof)
