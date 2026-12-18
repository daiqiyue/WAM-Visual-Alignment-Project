"""Decompose motion-induced command changes relative to matched-clean commands."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / 'v432_causal_motion_attention/verified.json'
TARGETS = ROOT / 'target_coverage.json'
ARMS = ('motion', 'shifted')
COMPONENTS = {'translation': slice(0, 3), 'rotation': slice(3, 6)}


def read(path):
    data = Path(path).read_bytes()
    return json.loads(data), sha256(data).hexdigest()


def direction(native, clean, changed):
    needed = (clean - native).ravel()
    tweak = (changed - native).ravel()
    scale = np.linalg.norm(needed)
    if scale == 0:
        return None
    fraction = np.dot(tweak, needed) / scale ** 2
    sideways = np.linalg.norm(tweak - fraction * needed) / scale
    return dict(toward_reference=float(fraction), orthogonal_fraction=float(sideways),
                norm_fraction=float(np.linalg.norm(tweak) / scale),
                closer=bool(np.linalg.norm(needed - tweak) < scale))


def gripper(native, clean, changed):
    matching_before = native == clean
    matching_after = changed == clean
    return dict(changes=int(np.count_nonzero(changed != native)),
                corrected=int(np.count_nonzero(~matching_before & matching_after)),
                introduced_errors=int(np.count_nonzero(matching_before & ~matching_after)),
                native_disagreement=int(np.count_nonzero(~matching_before)))


def readback(states):
    summaries = {}
    for component in COMPONENTS:
        summaries[component] = {}
        for arm in ARMS:
            rows = [r['arms'][arm][component] for r in states if r['arms'][arm][component] is not None]
            summaries[component][arm] = dict(
                states=len(rows), positive=sum(r['toward_reference'] > 0 for r in rows),
                closer=sum(r['closer'] for r in rows),
                median_projected_fraction=median(r['toward_reference'] for r in rows),
                median_orthogonal_fraction=median(r['orthogonal_fraction'] for r in rows),
                median_total_change_fraction=median(r['norm_fraction'] for r in rows),
            )
    summaries['gripper'] = {}
    for arm in ARMS:
        stats = [row['arms'][arm]['gripper'] for row in states]
        summaries['gripper'][arm] = {metric: sum(d[metric] for d in stats) for metric in stats[0]}
    return summaries


def run():
    audit, archive_hash = read(ARCHIVE)
    targets, target_hash = read(TARGETS)
    witness = {}
    for source, expected in audit['sources'].items():
        receipt, checksum = read(source)
        assert checksum == expected and receipt['plan'] == audit['plan']
        assert receipt['optimizer_updates'] == receipt['scored_rollouts'] == 0
        for row in receipt['rows']:
            key = row['case'], row['step']
            assert key not in witness
            witness[key] = row
    projected = {(r['case'], r['step']): r for r in targets['rows']}
    assert witness.keys() == projected.keys() and len(witness) == 48
    results = []
    for (case, step), row in sorted(witness.items()):
        plans = {name: np.asarray(value, dtype=np.float64)[:4] for name, value in row['actions'].items()}
        assert all(value.shape == (4, 7) and np.isfinite(value).all() for value in plans.values())
        native, clean = plans['native'], plans['matched_clean']
        arms = {}
        for arm in ARMS:
            changed = plans[arm]
            stats = {name: direction(native[:, c], clean[:, c], changed[:, c]) for name, c in COMPONENTS.items()}
            stats['gripper'] = gripper(native[:, 6], clean[:, 6], changed[:, 6])
            arms[arm] = stats
        target = projected[case, step]
        seen = target['in_view'] and target['real']['positive_nearby']
        results.append(dict(case=case, step=step, active_cells=row['active_cells'], target_nearby=seen, arms=arms))
    summary = {step: readback([r for r in results if r['step'] == step]) for step in (64, 192)}
    result = dict(scope='Retrospective action direction on matched physical states. Matched-clean commands are a '
                        'diagnostic reference, never an input to the motion cue.',
                  motion_source_sha256=archive_hash, target_source_sha256=target_hash,
                  compared_commands_per_state=4, results=summary, rows=results, new_scores=0, new_updates=0)
    with (ROOT / 'correction_direction.json').open('x') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    run()
