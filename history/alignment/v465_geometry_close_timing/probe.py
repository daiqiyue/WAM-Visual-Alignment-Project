"""Read the original clean grasp region as a causal closure-timing score."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from v33.common import digest, sha, write
from v463_clean_grasp_target_prior import probe as geometry


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
SUPPORT = geometry.ROOT / 'support_verified.json'
REFERENCE = geometry.ROOT / 'verified.json'
read = geometry.read
BANDS = {'close_now': (0, 0), '1_to_4': (1, 4), '5_to_8': (5, 8),
         '9_to_16': (9, 16), '17_to_32': (17, 32), 'over_32': (33, None)}


def distance(region, xyz):
    return np.linalg.norm((xyz - np.asarray(region['center'])) / np.asarray(region['radii']), axis=-1)


def freeze():
    assert not PLAN.exists()
    region, roster, reference = map(read, (SUPPORT, geometry.PLAN, REFERENCE))
    assert region['training_reference_count'] == 308 and region['held_episode_count'] == 71
    assert region['plus_inputs'] == region['optimizer_updates'] == 0
    assert reference['plan'] == roster['identity'] and reference['validation_scored'] == 71
    assert np.array_equal(distance(dict(center=[0, 0, 0], radii=[1, 2, 3]), [[1, 0, 0], [0, 3, 0]]), [1, 1.5])
    held = [r for r in roster['roster'] if r['split'] == 'validation']
    assert len(held) == len({r['episode'] for r in held}) == 71
    p = dict(sources={str(f): sha(f) for f in (Path(__file__), SUPPORT, geometry.PLAN, REFERENCE,
                                               Path(geometry.__file__), Path(geometry.prior.__file__))},
             inputs='Current XYZ and task identity only. Demonstration actions score the lead bands.',
             region='Frozen v463 training ellipsoid. No fitting or threshold selection.',
             evaluation='Every frame from reset through first sustained close, per-episode reporting.',
             bands=BANDS, maximum_distance=1.0, held=held, plus_inputs=0, optimizer_updates=0, new_rollouts=0)
    p['identity'] = digest(p)
    write(PLAN, p)
    print('CLEAN_CLOSE_TIMING_LOCKED', p['identity'], flush=True)


def counts(distance, lead, bands, threshold):
    inside = distance <= threshold
    metrics = {}
    for name, (lo, hi) in bands.items():
        frame = (lead >= lo) if hi is None else ((lead >= lo) & (lead <= hi))
        metrics[name] = dict(n=int(frame.sum()), inside=int(inside[frame].sum()))
    found = np.flatnonzero(inside)
    return metrics, int(lead[found[0]]) if found.size else None


def summarize(rows, bands):
    summary = {}
    for name in bands:
        group = [row['bands'][name] for row in rows if row['bands'][name]['n']]
        summary[name] = dict(episodes=len(group), frames=sum(r['n'] for r in group),
                             inside=sum(r['inside'] for r in group),
                             episode_mean_inside=float(np.mean([r['inside'] / r['n'] for r in group])))
    return summary


def run():
    p = read(PLAN)
    assert p['identity'] == digest({k: v for k, v in p.items() if k != 'identity'})
    assert all(sha(f) == h for f, h in p['sources'].items())
    reference = {r['episode']: r for r in read(REFERENCE)['rows']}
    regions = read(SUPPORT)['per_task_regions']
    rows = []
    for spec in p['held']:
        file = Path(spec['parquet'])
        assert sha(file) == spec['sha256']
        state, command = geometry.prior.load_episode(file, spec['length'])
        end = geometry.first_approach(command)
        old = reference[spec['episode']]
        assert (spec['task'], end) == (old['task'], old['close_step'])
        assert np.array_equal(state[end, :3], old['close_position'])
        score = distance(regions[str(spec['task'])], state[:end + 1, :3])
        assert np.isfinite(score).all()
        bands, lead = counts(score, np.arange(end, -1, -1), p['bands'], p['maximum_distance'])
        rows.append(dict(episode=spec['episode'], task=spec['task'], event_step=end,
                         band_distances=score.tolist(), bands=bands, first_entry_lead=lead))
    assert len(rows) == 71
    summary = summarize(rows, p['bands'])
    assert summary['close_now']['inside'] == read(SUPPORT)['held_counts']['correct_task']
    first = Counter('never' if r['first_entry_lead'] is None else
                    'within_8' if r['first_entry_lead'] <= 8 else
                    'within_32' if r['first_entry_lead'] <= 32 else 'over_32' for r in rows)
    out = ROOT / 'verified.json'
    assert not out.exists()
    write(out, dict(plan=p['identity'], summary=summary, first_entry_episodes=dict(first), rows=rows,
                    plus_inputs=0, optimizer_updates=0, new_rollouts=0))
    print('CLEAN_CLOSE_TIMING_MEASURED', summary, dict(first), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[cli.parse_args().stage]()
