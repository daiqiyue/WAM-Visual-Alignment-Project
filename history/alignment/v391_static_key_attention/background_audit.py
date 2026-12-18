"""Independently verify the frozen same-state comparison and its render artifacts."""

from argparse import ArgumentParser
from math import sqrt
from pathlib import Path
from statistics import mean, median

from v166_clean_object_motion_readout.probe import slurm_done
from v33.common import now, sha, write
from . import background_probe as probe


def distance(a, b):
    return sqrt(mean((a[i][j] - b[i][j]) ** 2 for i in range(4) for j in range(3)))


def run(job):
    slurm_done(job)
    plan = probe.checked()
    read = probe.screen.read
    folder = probe.screen.BASE / f'GPU_{job}'
    file = folder / 'completed_background_probe.json'
    data = read(file)
    assert data['plan'] == plan['identity_sha256'] and data['optimizer_updates'] == data['scored_rollouts'] == 0
    known = read(probe.paired_states.ARCHIVE)
    assert len(known['sources']) == 36
    for recording, hash_value in known['sources'].items():
        p = Path(recording)
        assert sha(folder / p.parent.name / p.name) == hash_value
    metrics = {}
    references = {r['case']: r for r in known['rows']}
    assert len(data['rows']) == len({(r['case'], r['phase']) for r in data['rows']}) == 48
    for phase in plan['phases']:
        subset = [r for r in data['rows'] if r['phase'] == phase]
        assert {r['case'] for r in subset} == references.keys()
        native_errors, candidate = [], {k: [] for k in data['selected']}
        clean_shifts, own_errors = ({k: [] for k in data['selected']} for _ in range(2))
        for row in subset:
            ref = references[row['case']]
            archived = ref['phases'][phase]
            assert (row['task'], row['clean'], row['seed']) == (ref['task'], ref['clean'], archived['seed'])
            base = archived['plans']
            native_errors.append(distance(base['background'], base['clean']))
            for arm in candidate:
                clean, background = row['candidate_clean'][arm], row['candidate_background'][arm]
                candidate[arm].append(distance(background, base['clean']))
                clean_shifts[arm].append(distance(clean, base['clean']))
                own_errors[arm].append(distance(background, clean))
        assert abs(median(native_errors) - data['summary'][phase]['median']['native']) < 1e-10
        metrics[phase] = {}
        for arm, vals in candidate.items():
            closer, equal = sum(a < b for a, b in zip(vals, native_errors, strict=True)), sum(a == b for a, b in zip(vals, native_errors, strict=True))
            assert abs(median(vals) - data['summary'][phase]['median'][arm]) < 1e-10
            assert abs(median(clean_shifts[arm]) - data['summary'][phase]['median'][f'{arm}_clean_change']) < 1e-10
            assert abs(median(own_errors[arm]) - data['summary'][phase]['median'][f'{arm}_own_clean']) < 1e-10
            metrics[phase][arm] = dict(cases=len(vals), closer=closer, equal=equal, against_native_clean_median=median(vals),
                                       against_own_clean_median=median(own_errors[arm]), clean_action_change=median(clean_shifts[arm]),
                                       native_median=median(native_errors))
    out = probe.screen.BASE / 'background_probe_verified.json'
    assert not out.exists()
    write(out, dict(utc=now(), job=job, source=str(file), source_sha256=sha(file), render_receipts_exact=36,
                    verified_physical_states=48, metrics=metrics, optimizer_updates=0, scored_rollouts=0))
    print(metrics, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('job')
    run(parser.parse_args().job)
