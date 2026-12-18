"""Audit the attainable success among identical-warp clean donor choices."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
W = HERE.parent


def read_rows(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def audit(paths):
    cases = []
    sources = {}
    for t in range(10):
        d = W/'scene_factor_audit/CPU_7558484'/f'task_{t}/audit.jsonl'
        traces = [r for r in read_rows(d) if r['arm'] in ('visual_visual','true_visual')]
        initial = {r['episode']: r['initial'] for r in traces if r['arm']=='visual_visual'}
        baseline = {r['episode']:r['success'] for r in traces if r['arm']=='visual_visual'}
        files = [d, W/'scene_retrieval_alignment/CPU_7559010'/f'task_{t}/audit.jsonl']
        traces += read_rows(files[1])
        for path in paths:
            file = path/f'task_{t}/trials.jsonl'
            files.append(file)
            traces += read_rows(file)
        for file in files:
            sources[str(file)] = sha256(file.read_bytes()).hexdigest()
        labels = defaultdict(dict)
        for r in traces:
            e, donor = r['episode'], r['source']
            assert r['initial']==initial[e]
            x = (r['success'], r['commands'], r.get('executed',r.get('steps')))
            assert labels[e].setdefault(donor, x)==x
        for e, want in sorted(baseline.items()):
            options = labels[e]
            good = [k for k,v in sorted(options.items()) if v[0]==1]
            assert all(x[2] is not None for x in options.values())
            cases.append(dict(episode=e,task=t,base=want,attempted=len(options),successful=len(good),
                              attainable=int(bool(good)),donors=sorted(options),successful_donors=good))
    assert len(cases)==70 and sum(r['base'] for r in cases)==53
    result = dict(episodes=len(cases), base=53, possible_with_tested_donors=sum(r['attainable'] for r in cases),
                  distinct_transfers=sum(r['attempted'] for r in cases),
                  recoverable_failures=[r['episode'] for r in cases if not r['base'] and r['attainable']],
                  remaining_tested_failures=[r['episode'] for r in cases if not r['attainable']],
                  sources=sources)
    name = 'combined' if paths else 'historical'
    out = HERE/f'ceiling_{name}.json'
    out.write_text(json.dumps(result,indent=2)+'\n')
    with (HERE/f'ceiling_{name}.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    print({k:v for k,v in result.items() if k!='sources'})


if __name__=='__main__':
    audit([Path(p) for p in sys.argv[1:]])
