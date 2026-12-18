"""Check whether familiar-looking starts predict frozen policy success or donor gains."""

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / 'v398_texture_rank_routing/archived_routing_readback.json'
PLAN = ROOT / 'risk_plan.json'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, indent=2)
        stream.write('\n')


def freeze():
    lock = read(ROOT / 'plan.json')
    archive = read(ARCHIVE)['rows']
    assert {r['case'] for r in archive} == {r['case'] for r in lock['starts']}
    write_new(PLAN, dict(sources={str(p): sha(p) for p in (ROOT / 'plan.json', ARCHIVE, Path(__file__))},
        cutoff=lock['cutoff'], rule='If the similarity is strictly below the locked cutoff, route entire episode to v119, otherwise v184.',
        protocol='Archived paired rollouts only. Both source checkpoints used the same initial observation and the original rollout suite.',
        rankings='Failure higher risk iff similarity lower. Count ties as one-half. Report overall and within each perturbation.',
        conditions='The router only reads the first observation. Case outcome and perturbation family enter reporting only.',
        fit=False, new_rollouts=0, updates=0))


def auc(rows):
    false = [r['similarity'] for r in rows if not r['v184_success']]
    true = [r['similarity'] for r in rows if r['v184_success']]
    return sum((f < s) + 0.5 * (f == s) for f in false for s in true) / (len(false) * len(true)) if false and true else None


def summary(rows):
    picked = [r for r in rows if r['donor_route']]
    losses = [r['case'] for r in picked if r['v184_success'] and not r['v119_success']]
    gains = [r['case'] for r in picked if r['v119_success'] and not r['v184_success']]
    return dict(count=len(rows), low_similarity=len(picked), native_successes=sum(r['v184_success'] for r in rows),
                native_failures_flagged=sum(not r['v184_success'] for r in picked), donor_successes=sum(r['v119_success'] for r in rows),
                archived_rule_successes=sum(r['rule_success'] for r in rows), gain=gains, loss=losses,
                physical_route_upper_bound=sum(r['v184_success'] or r['v119_success'] for r in rows),
                native_failure_auc=auc(rows))


def run():
    plan = read(PLAN)
    assert all(sha(Path(p)) == h for p, h in plan['sources'].items())
    audit = read(ROOT / 'verified.json')
    assert audit['cutoff'] == plan['cutoff']
    raw = Path(audit['source'])
    assert sha(raw) == audit['source_sha256'] and audit['plan'] == read(ROOT / 'plan.json')['identity_sha256']
    old = {r['case']: r for r in read(ARCHIVE)['rows']}
    rows = []
    for r in read(raw)['starts']:
        a = old[r['case']]
        assert r['category'] == a['category'] and r['task'] == a['task']
        donor = r['similarity'] < plan['cutoff']
        rows.append(dict(case=r['case'], task=r['task'], category=r['category'], similarity=r['similarity'],
                         v184_success=a['v184_success'], v119_success=a['v119_success'], donor_route=donor,
                         rule_success=a['v119_success'] if donor else a['v184_success']))
    assert len(rows) == len(old) == len({r['case'] for r in rows}) == 140
    groups = {cat: summary([r for r in rows if r['category'] == cat]) for cat in audit['audit'] if cat != 'clean_demo'}
    groups['Plus'] = summary([r for r in rows if r['category'] != 'Clean'])
    write_new(ROOT / 'risk_readback.json', dict(plan_sha256=sha(PLAN), verified_sha256=sha(ROOT / 'verified.json'),
              summary=groups, rows=rows, calibration_fits=0, scored_rollouts=0, updates=0))
    for category, result in groups.items():
        print(category, {k: len(v) if isinstance(v, list) else v for k, v in result.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'run'))
    {'freeze': freeze, 'run': run}[parser.parse_args().stage]()
