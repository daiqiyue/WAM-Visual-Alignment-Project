"""Pair fixed-state action errors by observation and summarize variation across tasks."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from v33.common import digest, sha, write

from . import probe


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'effect_plan.json'
OUT = ROOT / 'effects.json'
METRICS = ('xyz', 'rotation', 'grip_disagree')
PAIRS = (('task_region', 'native'), ('task_region', 'shifted_region'), ('shifted_region', 'native'))


def freeze():
    assert not PLAN.exists() and not (ROOT / 'verified.json').exists()
    source = probe.checked()
    config = dict(source_plan=source['identity_sha256'], source_code=sha(__file__),
                  comparison=[list(p) for p in PAIRS], metrics=METRICS, draws=10000, seed=464,
                  estimand='Paired candidate-minus-reference error, averaged within task then across ten tasks.',
                  interval='Descriptive 2.5 and 97.5 percentiles from task re-sampling. Separate each lead and held clean.')
    config['identity'] = digest(config)
    write(PLAN, config)


def effect(rows, index, candidate, reference, metric):
    grouped = {task: [] for task in range(10)}
    for row in rows:
        r = row['metrics']
        grouped[row['task']].append(r[candidate][metric] - r[reference][metric])
    assert all(grouped.values())
    tasks = np.asarray([np.mean(values) for values in grouped.values()])
    pooled = np.concatenate(list(grouped.values()))
    return dict(task_mean=float(tasks.mean()), task_values=tasks.tolist(),
                interval=np.quantile(tasks[index].mean(axis=1), [.025, .975]).tolist(),
                better=int((pooled < 0).sum()), worse=int((pooled > 0).sum()), equal=int((pooled == 0).sum()))


def run():
    config = probe.read(PLAN)
    assert config['identity'] == digest({k:v for k,v in config.items() if k != 'identity'})
    assert config['source_code'] == sha(__file__)
    source = ROOT / 'verified.json'
    measurements = probe.read(source)
    assert config['source_plan'] == measurements['plan'] == probe.checked()['identity_sha256']
    assert len(measurements['rows']) == 80 and len(measurements['held']) == 20
    assert measurements['optimizer_updates'] == measurements['new_rollouts'] == measurements['plus_fit_inputs'] == 0
    scopes = {str(t): [r for r in measurements['rows'].values() if r['lead'] == t] for t in (32, 16)}
    assert all(len(rows) == 40 for rows in scopes.values())
    scopes['clean_held'] = measurements['held']
    index = np.random.default_rng(config['seed']).integers(0, 10, (config['draws'], 10))
    findings = {name: {metric: {f'{a}_minus_{b}': effect(rows, index, a, b, metric)
                               for a, b in config['comparison']} for metric in config['metrics']}
                for name, rows in scopes.items()}
    assert not OUT.exists()
    write(OUT, dict(source=sha(source), plan=config['identity'], effects=findings))
    for name, group in findings.items():
        for metric, entries in group.items():
            print(name, metric, {k:(v['task_mean'], v['interval'], v['better'], v['worse']) for k,v in entries.items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[cli.parse_args().stage]()
