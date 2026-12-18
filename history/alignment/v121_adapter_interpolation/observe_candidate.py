"""Independently check completed candidate outcomes while a shard is running."""

import hashlib
import json
from pathlib import Path

from v33.common import now, write
from v94_parallel_predictive_evaluation.result_audit.audit import check_trial, paired

from .evaluation import ARM, BASE, EVAL, OUTPUT, cases_for_shard, checked, historical_rows, read


def observe_completed():
    manifest, protocol = checked()
    receipt = read(BASE/'native_reference_equivalence.json')
    historical = historical_rows(receipt)
    dispatch = read(EVAL/'dispatch.json')
    models = {ARM:dict(arm=ARM,step=5000,sha256=manifest['recipe_sha256']),
              'none':dict(arm='none',step=5000,sha256=manifest['historical_native_sha256'])}
    rows, checks = [], []
    for record in dispatch['records']:
        shard, job = record['shard'], record['job']
        path = EVAL/f'shard{shard}/GPU_{job}/status.json'
        if not path.is_file():
            continue
        source = path.read_bytes()
        status = json.loads(source)
        assert status['job'] == job and status['manifest_sha256'] == manifest['identity_sha256']
        cases = {c['case_id']:c for c in cases_for_shard(protocol,shard)}
        assert list(r['case_id'] for r in status['results']) == list(cases)[:len(status['results'])]
        if status['results']:
            assert status['renderer_probe']['all_four_exact'] and status['IPC']['bitwise_equal_physical_actions']
            assert all(status['inference']['reference_action_parity'].values())
        for scored in status['results']:
            cid = scored['case_id']
            case = cases[cid]
            dst = OUTPUT/'rollouts'/case['suite']/cid
            existing = historical[cid]
            actual = check_trial(dst,case,models[ARM],protocol['identity_sha256'],require_v94_observer=False)
            control = check_trial(Path(existing['metadata']).parent,case,models['none'],receipt['old_protocol_sha256'],
                                  require_v94_observer=False)
            assert actual['success'] == scored['success'] and actual['steps'] == scored['steps']
            assert all(str(control[key]) == existing[key] for key in ('success','steps','metadata_sha256'))
            rows.extend([actual,control])
        checks.append(dict(job=job,shard=shard,results=len(status['results']),status=status['status'],
                           source_sha256=hashlib.sha256(source).hexdigest()))
    assert len(rows) == len({(r['arm'],r['case_id']) for r in rows})
    summaries = {}
    for metric in ('Clean','OOD','Light Conditions','Background Textures','Sensor Noise'):
        selected = [r for r in rows if r['category']==metric or (metric=='OOD' and r['suite']=='plus')]
        if selected:
            summaries[metric] = dict(**paired(selected,'none',ARM),
                successes={arm:sum(r['success'] for r in selected if r['arm']==arm) for arm in models})
    out = dict(utc=now(),manifest_sha256=manifest['identity_sha256'],rollouts_verified=len(rows)//2,
               checks=checks,partial=len(rows)!=280,metrics=summaries,rows=rows)
    write(EVAL/'observed_progress.json',out)
    print(out['rollouts_verified'],out['metrics'],flush=True)


if __name__ == '__main__':
    observe_completed()
