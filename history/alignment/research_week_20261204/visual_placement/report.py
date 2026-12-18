from pathlib import Path
import csv,json,hashlib,sys

HERE=Path(__file__).resolve().parent
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def summarize(out):
    cases=[];ids=[];proofs={}
    for i in range(10):
        p=out/f'task_{i}/cases.csv';v=json.loads((p.parent/'verified.json').read_text())
        assert v['code']==sha(HERE/'run.py') and v['protocol']==sha(HERE/'protocol.md') and v['cases']==sha(p)
        proofs[str(i)]=sha(p);ids+=v['train_episodes']
        with p.open() as f:cases.extend(csv.DictReader(f))
    by={(int(r['episode']),r['arm']):r for r in cases};val={k[0] for k in by}
    assert len(ids)==len(set(ids))==308 and not set(ids)&val and len(val)==70 and len(cases)==len(by)==350
    with (out/'cases.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(cases[0]));w.writeheader();w.writerows(cases)
    scores={}
    for a in ('expert','short','source_shift','receiver_prior','receiver_truth'):
        rr=[r for r in cases if r['arm']==a]
        scores[a]={k:sum(int(r[k]) for r in rr) for k in ('initial','ever','endpoint','whole_task')}
    best=max(('source_shift','receiver_prior'),key=lambda a:scores[a]['endpoint'])
    score=scores[best]['endpoint']
    gates=dict(extended=score>=55 and score>=scores['short']['endpoint']+10,
               receiver=scores['receiver_truth']['endpoint']>=score+4)
    pairs={}
    for arm in scores:
        pairs[arm]={a:dict(wins=sum(int(by[e,arm]['endpoint'])>int(by[e,a]['endpoint']) for e in val),
                           losses=sum(int(by[e,arm]['endpoint'])<int(by[e,a]['endpoint']) for e in val)) for a in scores}
    result=dict(scores=scores,selected=best,gates=gates,pairs=pairs,train=308,validation=70,source_hashes=proofs,
                cases=sha(out/'cases.csv'),protocol=sha(HERE/'protocol.md'))
    (out/'verified.json').write_text(json.dumps(result,indent=2));print(scores,gates)
if __name__=='__main__':summarize(Path(sys.argv[1]))
