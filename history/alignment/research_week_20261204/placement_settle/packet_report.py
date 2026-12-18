"""Verify and compare the paired fixed-cadence placement experiments."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

ARMS=('base','timed_packet','aperture_packet')


def report(out):
    paired={}
    sources={}
    for t in range(10):
        p=out/f'task_{t}/trials.jsonl'
        sources[str(p)]=sha256(p.read_bytes()).hexdigest()
        for line in p.read_text().splitlines():
            r=json.loads(line)
            case=paired.setdefault(r['episode'],{})
            assert r['arm'] not in case
            case[r['arm']]=r
    assert len(paired)==70
    scores={}
    rows=[]
    for a in ARMS:
        q=[x[a] for e,x in sorted(paired.items())]
        scores[a]=dict(n_success=sum(v['success'] for v in q),triggered=sum(bool(v['holds']) for v in q),
                       holds=sum(len(v['holds']) for v in q),reused=sum(v['reused'] for v in q),
                       wins=[v['episode'] for v in q if v['success']>paired[v['episode']]['base']['success']],
                       losses=[v['episode'] for v in q if v['success']<paired[v['episode']]['base']['success']])
        for v in q:
            orig=paired[v['episode']]['base']
            assert (v['source'],v['initial'],v['available_windows'])==(orig['source'],orig['initial'],orig['available_windows'])
            if not v['holds']:
                assert v['commands']==orig['commands'] and v['success']==orig['success']
            row={k:v[k] for k in ('task','episode','source','arm','executed','success','reused','available_windows')}
            row['n_holds']=len(v['holds'])
            row['hold_steps']=','.join(str(k['physical']) for k in v['holds'])
            rows.append(row)
    assert scores['base']['n_success']==53 and not scores['base']['triggered']
    score=scores['aperture_packet']['n_success']
    eligible=score>=56 and score>scores['timed_packet']['n_success']
    p=out/'cases.csv'
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    result=dict(scores=scores,episodes=len(paired),eligible_for_development=eligible,sources=sources,
                protocol=sha256((out.parent/'PACKET_PROTOCOL.md').read_bytes()).hexdigest(),
                cases=sha256(p.read_bytes()).hexdigest())
    (out/'verified.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='sources'},flush=True)


if __name__=='__main__':
    report(Path(sys.argv[1]))
