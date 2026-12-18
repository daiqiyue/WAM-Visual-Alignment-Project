"""Audit completed rows while the fixed two shards continue executing."""
from v33.common import now, write
from .audit import audit_one
from .common import BASE, checked, read


def main():
    plan, _ = checked()
    by_id = {entry['case']['case_id']: entry for entry in plan['cases']}
    states = [read(path) for path in sorted((BASE / 'evaluation/four').glob('shard*/status.json'))]
    rows = [audit_one(by_id[record['case_id']], plan, record) for shard in states for record in shard['results']]
    assert len(rows) == len({r['case_id'] for r in rows})
    results = {}
    for label in ('Clean', 'Light Conditions', 'Background Textures', 'Sensor Noise', 'OOD'):
        group = [r for r in rows if r['suite']=='plus'] if label == 'OOD' else [r for r in rows if r['category']==label]
        results[label] = dict(cases=len(group), replan4=sum(r['replan4_success'] for r in group),
            incumbent8=sum(r['reference8_success'] for r in group),
            gains=[r['case_id'] for r in group if r['replan4_success'] > r['reference8_success']],
            losses=[r['case_id'] for r in group if r['replan4_success'] < r['reference8_success']])
    write(BASE / 'verified_partial.json', dict(utc=now(), scope='Actual complete rows observed so far; fixed trial order',
                                             results=results, rows=rows))
    print(len(rows), results, flush=True)


if __name__ == '__main__':
    main()
