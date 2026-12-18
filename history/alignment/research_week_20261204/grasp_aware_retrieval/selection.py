"""Rank clean demonstrations by whether the existing warp follows the object at grasp."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.grasp_handoff.model import read, sha
from research_week_20261204.scene_registered_demo.run import choose, displacement

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / 'v318_original_grasp_events'
ARMS = ('geometry', 'start_penalty', 'grasp_penalty')


def donor_annotations(task, names, library):
    proof = read(SOURCE / 'verified.json')
    path, = SOURCE.glob(f'CPU_*_t{task}/completed.json')
    assert sha(path) == proof['sources'][str(path)]
    expected = {v['e']: len(v['cmd']) for v in library}
    items = {}
    for row in read(path)['rows']:
        e = row['episode']
        if e not in expected:
            continue
        assert row['split'] == 'train' and e not in items
        times = {}
        for annot in row['labels']:
            name = annot['target']
            start = int(annot['contact_step']) // 8 * 8
            assert name in names and 0 <= start < expected[e]
            times[name] = min(times.get(name, start), start)
        assert times
        items[e] = {
            names.index(name): np.unique([max(0, k-8), k]) for name, k in times.items()
        }
    assert items.keys() == expected.keys()
    assert len({tuple(sorted(a)) for a in items.values()}) == 1
    return items


def rankings(library, annotations, hand, points):
    rows = []
    observed = np.vstack([hand[:3], points])
    observed_rot = Rotation.from_rotvec(hand[3:6])
    for donor in library:
        start = donor['pose'][0]
        expected = np.vstack([start[:3], donor['points']])
        delta = observed - expected
        rot = (observed_rot * Rotation.from_rotvec(start[3:6]).inv()).magnitude()
        dist = np.square(delta[1:] - delta[0]).sum(1).mean() + (.1 * rot)**2
        event_cost, endpoint_cost = [], []
        start_shift = displacement(start[None, :3], expected, observed)[0, :2]
        events = annotations[donor['e']]
        for role, slots in events.items():
            subject = delta[role+1, :2]
            phase_shift = displacement(donor['pose'][slots, :3], expected, observed)[:, :2]
            event_cost.append(float(np.square(phase_shift - subject).sum(1).mean()))
            endpoint_cost.append(float(np.square(start_shift - subject).sum()))
        score = dict(geometry=float(dist), start_penalty=float(dist)+float(np.mean(endpoint_cost)),
                     grasp_penalty=float(dist)+float(np.mean(event_cost)))
        rows.append(dict(donor=donor['e'], scores=score, contact_terms=event_cost, start_terms=endpoint_cost))
    chosen = {arm: min(rows, key=lambda r: r['scores'][arm])['donor'] for arm in ARMS}
    assert chosen['geometry'] == choose(library, hand, points)['e']
    return chosen, rows
