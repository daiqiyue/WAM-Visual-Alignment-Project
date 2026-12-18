"""Check archived 19-by-19 proposals against exact layout landmarks."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import audit
from ..camera_geometry_gate.qualify import read, sha, write


FIRST = audit.WEEK / 'two_view_layout_guard/development_7593619/verified.json'
SECOND = audit.WEEK / 'heldout_reporting/confirmation_results/verified.json'
CALIBRATION = audit.WEEK / 'two_view_layout_guard/GPU_7593619/thresholds.json'


def proposals():
    first, second = read(FIRST), read(SECOND)
    assert first['calibration'] == 7593619 and first['plus_training_inputs'] == second['plus_training_inputs'] == 0
    assert second['selected'] == 'uniform_and_two_view'
    return {('A', r['case']): r for r in first['rows']} | {('B', r['case']): r for r in second['rows']}


def score(rows, threshold):
    triggered = [r for r in rows if r['proposal_score'] is not None and r['proposal_score'] > threshold]
    measurements = [r for r in rows if r['horizontal_error_cm'] is not None]
    return dict(cases=len(rows), proposed=len(measurements), higher_than_clean_threshold=len(triggered),
                triggered_below_old_grid_lower_bound=sum(r['better_than_any_old_point'] for r in triggered),
                below_old_grid_lower_bound=sum(r['better_than_any_old_point'] for r in measurements),
                median_horizontal_error_cm=float(np.median([r['horizontal_error_cm'] for r in measurements]))
                if measurements else None,
                triggered_median_error_cm=float(np.median([r['horizontal_error_cm'] for r in triggered]))
                if triggered else None)


def run(root):
    plan = audit.checked()
    output = root / 'proposal_readback.json'
    measurement = root / 'verified.json'
    evidence = read(measurement)
    assert evidence['lock'] == sha(audit.LOCK) and evidence['new_policy_rollouts'] == 0
    for path, digest in evidence['sources'].items():
        assert sha(Path(path)) == digest
    threshold = read(CALIBRATION)['thresholds']['two_view']
    assert threshold > 0
    rows, strata = [], defaultdict(list)
    data = proposals()
    sources = {str(p): sha(p) for p in (FIRST, SECOND, CALIBRATION, measurement, Path(__file__))}
    cases = evidence['rows']
    assert {r['case'] for r in cases} == plan['cases'].keys()
    for r in cases:
        panel, cid = r['panel'], r['case']
        stored = data[panel, cid]
        if panel == 'A':
            path = Path(stored['actual_receipt'])
            proof = read(path)
            route = proof['decision']['original']
            estimate = proof['decision']['geometry']['two_view']
            assert stored['geometric_evidence']['two_view'] == estimate
        else:
            path = Path(stored['source'])
            proof = read(path)
            route = proof['route']['original']
            estimate = proof['route']['geometry']
        assert route == r['actor'] and proof['case'] == cid
        assert proof['first']['post_warmup_simulator_state_sha256'] == r['physics']
        assert route == 'retrieval' or estimate is None
        sources[str(path)] = sha(path)
        result = dict(case=cid, panel=panel, actor=route, category=r['category'], goal=None,
                      proposal_score=None, horizontal_error_cm=None, old_grid_lower_bound_cm=None,
                      better_than_any_old_point=False,
                      observed_route_delta=sum(x['router']-x['native'] for x in r['results']))
        if estimate is not None:
            landmark, = [goal for goal in r['landmarks'] if goal['name'] == estimate['goal']]
            assert not landmark['fixed'] and max(map(abs, estimate['offset_cm'])) > 4
            error = 100*float(np.linalg.norm(np.array(estimate['xyz'][:2]) - landmark['true_xyz'][:2]))
            bound = landmark['unavoidable_xy_error_cm']
            result.update(goal=estimate['goal'], proposal_score=estimate['score'], horizontal_error_cm=error,
                          old_grid_lower_bound_cm=bound, better_than_any_old_point=error < bound - 1e-3)
        rows.append(result)
        group = f"{panel} / {r['category']}"
        strata[group].append(result)
        if route == 'retrieval':
            strata[group + ' / routed to retrieval'].append(result)
            if result['observed_route_delta'] < 0:
                strata[group + ' / router fewer successes'].append(result)
    summary = {name: score(rows, threshold) for name, rows in strata.items()}
    write(output, dict(sources=sources, frozen_clean_threshold=threshold, summaries=summary, rows=rows,
                       new_policy_rollouts=0, plus_training_inputs=0, live_broad_cases_accessed=0))
    print('Verified previously computed expanded-grid readouts', summary, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('diagnostic_output', type=Path)
    run(parser.parse_args().diagnostic_output)
