"""Aggregate paired live scores and preserve the frozen contextual routing evidence."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.independent_registration import run as baseline

from .fit import HERE, PLAN
from .live import LOCK, existing


def preserve_fit(fit_job):
    base = HERE / f'GPU_{fit_job}'
    model, frames, result = (base / name for name in ('weights.json', 'frame_hashes.json', 'verified.json'))
    proof = read(result)
    assert proof['weights'] == sha(model) and proof['frame_hashes'] == sha(frames)
    assert proof['lock'] == sha(PLAN) and proof['plus_training_inputs'] == 0
    publish(base, {str(p): sha(p) for p in (model,frames,result)},
            f'static_context_weights_{fit_job}', 'shared_fit_receipt.json', reserved_bytes=512_000_000)


def paired(rows, challenger, control):
    diff = np.array([r[challenger]-r[control] for r in rows])
    clustered = np.stack([diff[[r['task'] == i for r in rows]] for i in range(10)])
    rng = np.random.default_rng(46)
    replay = clustered.mean(axis=1)[rng.integers(0, 10, (20000,10))].mean(axis=1)
    return dict(gain=int((diff>0).sum()), loss=int((diff<0).sum()), pct=float(diff.mean()*100),
                task_cluster_95_pct=(np.quantile(replay,[.025,.975])*100).tolist())


def archive(fit_job):
    old_lock, digest = baseline.inputs()
    protocol = read(LOCK)
    assert protocol['parent'] == digest and protocol['clean_fit'] == sha(PLAN)
    point = old_lock['checkpoints']['0']
    rows, checked = [], {}
    for cid in protocol['cases']:
        case = old_lock['records'][cid]['case']
        trial = existing(case, sha(LOCK))
        assert trial and trial['fit_job'] == fit_job
        previous = baseline.checked_group(baseline.RUNS / 'order_0', case, digest, 0, point['digest'])
        assert set(previous) == set(old_lock['arms'])
        static, uniform = (trial['decision']['choices'][m] for m in ('static','uniform'))
        executed = previous[static]
        assert trial['first'] == executed['first'] and trial['success'] == executed['success']
        assert all(trial['assets'][k] == executed['assets'][k] for k in ('actions.npy', 'action_trace.jsonl'))
        assert trial['uniform_reference'] == previous[uniform]['receipt'] and trial['uniform_success'] == previous[uniform]['success']
        path = Path(trial['receipt'])
        checked[path] = sha(path)
        checked.update({path.with_name(name): expected for name,expected in trial['assets'].items()})
        rows.append(dict(case=cid, task=case['task_index'], category=case['category'], native=int(previous['native']['success']),
                         original=int(previous['router']['success']), static=int(trial['success']),
                         uniform_counterfactual=int(trial['uniform_success']), original_actor=previous['router']['choice'],
                         static_actor=static, uniform_actor=uniform,
                         appearance_score=trial['decision']['original_score'], static_score=trial['decision']['scores']['static'],
                         uniform_score=trial['decision']['scores']['uniform']))
    assert len(rows) == len({r['case'] for r in rows}) == 140
    categories = {r['category'] for r in rows} | {'OOD'}
    measures = {}
    for category in sorted(categories):
        selected = [x for x in rows if x['category'] != 'Clean' and category == 'OOD' or x['category'] == category]
        measures[category] = dict(cases=len(selected), successes={a: sum(r[a] for r in selected)
                 for a in ('native','original','static','uniform_counterfactual')},
                 static_rerouted=sum(r['original_actor'] != r['static_actor'] for r in selected),
                 uniform_rerouted=sum(r['original_actor'] != r['uniform_actor'] for r in selected),
                 paired={c: paired(selected,'static',c) for c in ('original', 'native','uniform_counterfactual')})
    assert measures['Clean']['cases'] == 20 and measures['OOD']['cases'] == 120
    fit_dir = HERE / f'GPU_{fit_job}'
    output = HERE / f'development_{fit_job}'
    output.mkdir()
    with (output / 'paired.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    proof = output / 'verified.json'
    write(proof, dict(lock=sha(LOCK), model_job=fit_job, model=sha(fit_dir / 'weights.json'),
                      live_rollouts=140, uniform_counterfactual_rollouts=0, outcomes=measures,
                      rows=rows, plus_training_inputs=0))
    checked.update({p: sha(p) for p in (LOCK, PLAN, proof, output / 'paired.csv', fit_dir / 'weights.json',
                  fit_dir / 'frame_hashes.json', fit_dir / 'verified.json')})
    bundle = output / 'evidence.zip'
    manifest = {str(p.relative_to(HERE)): h for p,h in checked.items()}
    with ZipFile(bundle, 'x', ZIP_DEFLATED) as archive:
        for path in sorted(checked):
            archive.write(path, path.relative_to(HERE))
        archive.writestr('SHA256.json', json.dumps(manifest, indent=2))
    from hashlib import sha256
    with ZipFile(bundle) as archive:
        assert json.loads(archive.read('SHA256.json')) == manifest
        assert all(sha256(archive.read(k)).hexdigest() == h for k,h in manifest.items())
    publish(output, {str(bundle): sha(bundle)}, f'static_context_routing_fit_{fit_job}',
            'shared_receipt.json', reserved_bytes=512_000_000)
    print({k: v['successes'] for k,v in measures.items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('fit_job', type=int)
    cli.add_argument('--fit-only', action='store_true')
    args = cli.parse_args()
    (preserve_fit if args.fit_only else archive)(args.fit_job)
