"""Measure complementarity of the two independently executed frozen geometry probes."""

from pathlib import Path

import numpy as np

from v33.common import sha, write

from . import analyze as a


def run():
    probes = (a.exterior, a.wrist)
    paths = [probe.ROOT / 'verified.json' for probe in probes]
    readouts = [a.read(p) for p in paths]
    assert all(doc['plan'] == probe.checked()['identity_sha256'] for doc, probe in zip(readouts, probes, strict=True))
    assert all(sha(path) == value for doc in readouts for path, value in doc['sources'].items())
    left, right = (doc['rows'] for doc in readouts)
    archive = a.read(a.ARCHIVE)['rows']
    hard = set(a.read(a.HISTORY)['synopsis']['Background Textures']['failed_all'])
    assert set(left) == set(right) == set(archive) and len(archive) == 80
    rows = []
    for key, old in archive.items():
        l, r = left[key], right[key]
        assert l['seed'] == r['seed'] == old['seed'] and l['physics'] == r['physics'] == old['exact_physics']
        assert l['blocks']['native'] == r['blocks']['native'] == old['blocks']['ood']
        native, clean = (np.asarray(old['blocks'][n], dtype=np.float64)[:4, :3] for n in ('ood', 'clean'))
        error = np.mean((clean - native)**2)
        case, _ = key.rsplit(':', 1)
        arms = {}
        for name in ('task_region', 'shifted_region'):
            x, y = (np.asarray(packet['blocks'][name], dtype=np.float64)[:4, :3] for packet in (l, r))
            dx, dy = x - native, y - native
            # Additive estimate in executed-command space, with no new model call.
            sum_both = x + y - native
            scored = {scope:a.decompose(native, block, clean) for scope, block in
                      (('exterior', x), ('wrist', y), ('sum', sum_both))}
            alignment = np.linalg.norm(dx) * np.linalg.norm(dy)
            arms[name] = dict(metrics=scored, origin_dot_cos=float((dx*dy).sum()/alignment) if alignment else None,
                              both_improve=scored['exterior']['gain'] > 0 and scored['wrist']['gain'] > 0,
                              either_improves=max(scored['exterior']['gain'], scored['wrist']['gain']) > 0)
        rows.append(dict(case=case, lead=l['lead'], hard=case in hard, baseline_mse=float(error), arms=arms))
    summary = {}
    for lead in (32,16):
        lead_rows = [r for r in rows if r['lead'] == lead]
        assert len(lead_rows) == 40
        groups = dict(all=lead_rows, shared_failures=[r for r in lead_rows if r['hard']])
        summary[lead] = {}
        for name, group in groups.items():
            scores = {}
            for arm in ('task_region','shifted_region'):
                values = [r['arms'][arm] for r in group]
                directions = [x['origin_dot_cos'] for x in values if x['origin_dot_cos'] is not None]
                baseline = sum(r['baseline_mse'] for r in group)
                scores[arm] = dict(episodes=len(group),
                    median_cross_view_cos=float(np.median(directions)) if directions else None,
                    both_improve=sum(r['both_improve'] for r in values), either_improves=sum(r['either_improves'] for r in values),
                    relative_mse_reduction={scope:sum(r['metrics'][scope]['gain'] for r in values)/baseline
                                            for scope in ('exterior','wrist','sum')},
                    sum_improves=sum(r['metrics']['sum']['gain'] > 0 for r in values))
            summary[lead][name] = scores
    target = a.ROOT / 'cross_view_linear_readback.json'
    assert not target.exists()
    write(target, dict(sources={str(p):sha(p) for p in (*paths, a.ARCHIVE, a.HISTORY, Path(__file__))},
                       summary=summary, rows=rows, model_forward=False, policy_is_deployable=False,
                       scope='Arithmetic sum of two measured corrections to the same frozen action. Not a jointly measured reader.'))
    print('GEOMETRY_CROSS_VIEW_LINEAR_MEASURED', summary, flush=True)


if __name__ == '__main__':
    run()
