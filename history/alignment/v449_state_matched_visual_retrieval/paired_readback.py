"""Audit episode-paired effects of expanding the clean visual reference pool."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
PLAN = ROOT / 'paired_plan.json'
SUPPORT = BASE / 'v448_clean_pose_bank_support/completed.json'
ARMS = ('native', 'sparse', 'state_matched', 'state_matched_shifted')
PAIRS = ('native', 'sparse', 'state_matched_shifted')


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def write(p, result):
    with p.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')


def freeze():
    write(PLAN, dict(sources={str(p): sha(p) for p in (Path(__file__), ROOT/'plan.json', SUPPORT)},
          paired_against=PAIRS, primary='state_matched minus comparison for first-four XYZ and all-eight gripper mismatch',
          rotation='first four poses, no aggregation with XYZ',
          cohorts='Report all, reproduction (20 previously measured), and additional (51 independent episodes).',
          task_resampling='Descriptive equal-task bootstrap, 20,000 replicates with seed 449.',
          coverage_link='Report clean-only Spearman association of current reference distance and state-matched effect on XYZ.',
          optimizer_updates=0, plus_inputs=0, new_rollouts=0))


def describe(row):
    truth = np.asarray(row['demonstrated'], dtype=np.float64)
    metric = {}
    for arm in ARMS:
        values = np.asarray(row['blocks'][arm], dtype=np.float64)
        assert truth.shape == values.shape == (8, 7)
        metric[arm] = dict(xyz=float(np.sqrt(np.mean((values[:4, :3]-truth[:4, :3])**2))),
            rotation=float(np.sqrt(np.mean((values[:4, 3:6]-truth[:4, 3:6])**2))),
            grip=int(np.count_nonzero((values[:, 6] < .5) != (truth[:, 6] < .5))))
    return dict(episode=row['episode'], task=row['task'], frame=row['frame'], distance=row['closest'], metrics=metric)


def contrast(rows, condition, metric):
    deltas = np.array([r['metrics']['state_matched'][metric]-r['metrics'][condition][metric] for r in rows])
    task = np.array([r['task'] for r in rows])
    averages = np.array([deltas[task == i].mean() for i in sorted(set(task))])
    rng = np.random.default_rng(449)
    sample = rng.integers(0, len(averages), size=(20_000, len(averages)))
    return dict(episode_mean=float(deltas.mean()), task_equal_mean=float(averages.mean()),
                task_descriptive_95=np.quantile(averages[sample].mean(axis=1), (.025, .975)).tolist(),
                better=int((deltas < -1e-12).sum()), worse=int((deltas > 1e-12).sum()))


def run(job):
    from scipy.stats import spearmanr

    p = read(PLAN)
    assert all(sha(Path(f)) == h for f, h in p['sources'].items())
    v = read(ROOT/'verified.json')
    raw = ROOT/f'GPU_{job}/completed.json'
    assert v['source'] == sha(raw) and v['updated'] == v['new_rollouts'] == 0
    old = set(read(ROOT/'plan.json')['previous_held'])
    items = [describe(r) for r in read(raw)['rows']]
    cohorts = dict(all=items, reproduced=[r for r in items if r['episode'] in old], additional=[r for r in items if r['episode'] not in old])
    assert [len(v) for v in cohorts.values()] == [71, 20, 51]
    summary = {}
    for name, rows in cohorts.items():
        rho = spearmanr([r['distance'] for r in rows], [r['metrics']['state_matched']['xyz']-r['metrics']['sparse']['xyz'] for r in rows]).statistic
        summary[name] = dict(n=len(rows), paired={b:{m:contrast(rows,b,m) for m in ('xyz','rotation','grip')} for b in PAIRS},
                             proximity_gain_rho=float(rho) if np.isfinite(rho) else None)
    write(ROOT/'paired_verified.json', dict(plan_sha256=sha(PLAN), source=sha(raw), summary=summary, rows=items))
    for name, r in summary.items():
        print(name, r['n'], {b:r['paired'][b]['xyz'] for b in PAIRS}, r['proximity_gain_rho'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    m = cli.add_subparsers(dest='stage', required=True)
    m.add_parser('freeze')
    m.add_parser('run').add_argument('job')
    a = vars(cli.parse_args())
    {'freeze': freeze, 'run': run}[a.pop('stage')](**a)
