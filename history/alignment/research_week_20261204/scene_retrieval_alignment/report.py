import csv,json,sys
from pathlib import Path
from hashlib import sha256

def readrows(f):
    with f.open() as src:
        return list(csv.DictReader(src))

def main(out):
    arms=('base','rank','shuffled')
    w=out.parent.parent
    data=[r for t in range(10) for r in readrows(out/f'task_{t}'/'cases.csv')]
    by={(r['episode'],r['arm']):r for r in data};ids=sorted({e for e,a in by},key=int)
    assert len(by)==len(data)==210 and len(ids)==70
    old=readrows(w/'scene_factor_audit/CPU_7558484/cases.csv')
    truth={r['episode']:r['source'] for r in old if r['arm']=='true_visual'}
    results={}
    for a in arms:
        cells=[by[e,a] for e in ids]
        results[a]=dict(success=sum(int(r['whole_task']) for r in cells),
            teacher_agreement=sum(r['source']==truth[r['episode']] for r in cells),
            changed=sum(r['source']!=by[r['episode'],'base']['source'] for r in cells),
            wins=[e for e in ids if by[e,a]['whole_task']>by[e,'base']['whole_task']],
            losses=[e for e in ids if by[e,a]['whole_task']<by[e,'base']['whole_task']])
    with (out/'cases.csv').open('x') as f:
        o=csv.DictWriter(f,fieldnames=list(data[0]));o.writeheader();o.writerows(data)
    (out/'verified.json').write_text(json.dumps(dict(episodes=len(ids),arms=results,
          cases_sha256=sha256((out/'cases.csv').read_bytes()).hexdigest()),indent=2))
    print(results)

if __name__=='__main__':main(Path(sys.argv[1]))
