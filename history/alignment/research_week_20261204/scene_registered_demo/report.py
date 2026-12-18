import csv,sys,json,hashlib
from pathlib import Path

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def main(out):
    rr=[];train=[];val=[];root=Path(__file__).resolve().parent
    for t in range(10):
        d=out/f'task_{t}';s=json.loads((d/'verified.json').read_bytes())
        assert sha(d/'cases.csv')==s['rows'] and sha(root/'protocol.md')==s['protocol'] and sha(root/'run.py')==s['code']
        train.extend(s['train_ids']);val.extend(s['val_ids'])
        with (d/'cases.csv').open() as f:rr.extend(csv.DictReader(f))
    assert len(set(train))==len(train)==308 and len(set(val))==len(val)==70 and not set(train)&set(val)
    assert len(rr)==len({(r['arm'],r['episode']) for r in rr})==280
    with (out/'cases.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    scores={a:{k:sum(int(r[k]) for r in rr if r['arm']==a) for k in ('success','first_placement_ever','first_placement_final')} for a in ('expert','mean','first_dino','true_layout')}
    gate=scores['expert']['success']>=60 and scores['true_layout']['success']>=max(55,scores['mean']['success']+5)
    (out/'verified.json').write_text(json.dumps(dict(scores=scores,eligible_for_visual_fit=gate,rows=sha(out/'cases.csv'),train=308,validation=70),indent=2))
    print(scores,gate)
if __name__=='__main__':main(Path(sys.argv[1]))
