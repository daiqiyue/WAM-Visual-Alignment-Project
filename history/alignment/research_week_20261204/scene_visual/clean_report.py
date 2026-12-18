import csv,sys,json,hashlib
from pathlib import Path
def get(f):
    with f.open() as s:return list(csv.DictReader(s))
def main(out):
    r=[v for i in range(10) for v in get(out/f'task_{i}/cases.csv')]
    assert len(r)==len({(v['episode'],v['arm']) for v in r})==210
    ids=set(v['episode'] for v in r);assert len(ids)==70
    by={(v['episode'],v['arm']):int(v['whole_task']) for v in r}
    scores={a:sum(by[e,a] for e in ids) for a in ('mean','dino','shuffled')}
    gate=scores['dino']>=max(55,scores['mean']+3,scores['shuffled']+3)
    pairs={a:{'wins':sum(by[e,'dino']>by[e,a] for e in ids),'losses':sum(by[e,'dino']<by[e,a] for e in ids)} for a in ('mean','shuffled')}
    with (out/'cases.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
    (out/'verified.json').write_text(json.dumps(dict(scores=scores,pairs=pairs,eligible_for_development=gate,
          cases=hashlib.sha256((out/'cases.csv').read_bytes()).hexdigest()),indent=2));print(scores)
if __name__=='__main__':main(Path(sys.argv[1]))
