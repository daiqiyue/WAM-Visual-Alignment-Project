"""Compare initial-observation gates on the same complete development panel."""

from collections import Counter
from pathlib import Path

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from .report import paired


HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
BASE = WEEK/'independent_registration/results_0/verified.json'
UNIFORM = HERE/'uniform_live/results/verified.json'
RENDERED = HERE/'matched_render/development_7593492/verified.json'
GEOMETRY = WEEK/'two_view_layout_guard/development_7593619/verified.json'
OUT = HERE/'paired_completed_route_gates.json'
ARMS = ('native', 'router', 'scene_registered', 'uniform', 'matched_static', 'matched_uniform',
        'two_view', 'uniform_and_two_view', 'matched_static_and_two_view')


def row_map(proof):
    rows = {r['case']: r for r in proof['rows']}
    assert len(rows) == len(proof['rows']) == 140 and not proof['plus_training_inputs']
    return rows


def compare():
    assert not OUT.exists()
    proofs = [read(path) for path in (BASE, UNIFORM, RENDERED, GEOMETRY)]
    assert proofs[0]['lock'] == sha(BASE.parent.parent/'execution.json')
    assert proofs[1]['lock'] == sha(UNIFORM.parent.parent/'development_execution.json')
    assert all(proof['lock'] == sha(path.parent.parent/'development_execution.json')
               for path,proof in zip((RENDERED,GEOMETRY),proofs[2:],strict=True))
    b, u, s, g = map(row_map, proofs)
    assert set(b) == set(u) == set(s) == set(g)
    rows = []
    for cid, source in sorted(b.items()):
        uniform, matched, geometry = u[cid], s[cid], g[cid]
        task, category = source['task'], source['category']
        assert all((a['task'], a['category']) == (task, category) for a in (uniform, matched, geometry))
        assert source['router'] == uniform['original'] == matched['original'] == geometry['original']
        assert source['route'] == matched['original_actor'] == geometry['original_actor']
        route = dict(uniform=uniform['actor'], matched_static=matched['static_actor'],
                     matched_uniform=matched['uniform_actor'], two_view=geometry['two_view_actor'])
        # Each gate can only retain the original actor or switch it to native.
        assert all(a in ('native',source['route']) for a in route.values())
        expected = dict(uniform=uniform['uniform'], matched_static=matched['static'],
                        matched_uniform=matched['uniform_counterfactual'], two_view=geometry['two_view'])
        assert all(source[actor] == expected[arm] for arm, actor in route.items())
        routes = dict(uniform_and_two_view='native' if 'native' in (route['uniform'],route['two_view']) else 'retrieval',
                      matched_static_and_two_view='native' if 'native' in (route['matched_static'],route['two_view']) else 'retrieval')
        rows.append(dict(case=cid, task=task, category=category,
                         native=source['native'], router=source['router'], scene_registered=source['registered'],
                         **expected, **{arm:source[a] for arm,a in routes.items()}, actors={**route,**routes}))
    assert Counter(r['category'] for r in rows)['Clean'] == 20
    groups = {}
    for category in sorted({'OOD', *(r['category'] for r in rows)}):
        selected = [r for r in rows if r['category']==category or category=='OOD' and r['category']!='Clean']
        groups[category] = dict(n=len(selected), successes={a:sum(r[a] for r in selected) for a in ARMS},
                                paired_over_router={a:paired(selected,a,'router') for a in ARMS if a!='router'})
    write(OUT, dict(sources={str(p):sha(p) for p in (Path(__file__), BASE, UNIFORM, RENDERED, GEOMETRY)},
                    scope='Exposed development panel, order zero, 140 matched physical starts',
                    counts=groups, rows=rows, new_rollouts=0, plus_training_inputs=0, confirmation_scores_used=0,
                    equivalent_actor_reuse=['matched_uniform','uniform_and_two_view','matched_static_and_two_view']))
    print({k: v['successes'] for k,v in groups.items()}, flush=True)


if __name__=='__main__':
    compare()
