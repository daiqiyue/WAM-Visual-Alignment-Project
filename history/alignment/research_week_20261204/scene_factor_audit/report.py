import csv,json,sys
from pathlib import Path
from hashlib import sha256

def main(out):
    r=[]
    for t in range(10):
        with (out/f'task_{t}/cases.csv').open() as f:r.extend(csv.DictReader(f))
    by={(int(v['episode']),v['arm']):v for v in r};ids={e for e,a in by}
    assert len(r)==len(by)==280 and len(ids)==70
    arms=['visual_visual','true_visual','visual_true','true_true']
    scores={a:sum(int(by[e,a]['whole_task']) for e in ids) for a in arms}
    pairs={}
    for a in arms:
        for b in arms:
            wins=[e for e in sorted(ids) if int(by[e,a]['whole_task'])>int(by[e,b]['whole_task'])]
            losses=[e for e in sorted(ids) if int(by[e,a]['whole_task'])<int(by[e,b]['whole_task'])]
            pairs[a+' vs '+b]=dict(wins=wins,losses=losses)
    different=sum(by[e,'true_true']['source']!=by[e,'visual_visual']['source'] for e in ids)
    for e in ids:
        assert by[e,'true_visual']['source']==by[e,'true_true']['source']
        assert by[e,'visual_true']['source']==by[e,'visual_visual']['source']
    with (out/'cases.csv').open('x') as f:
        writer=csv.DictWriter(f,fieldnames=list(r[0]));writer.writeheader();writer.writerows(r)
    (out/'verified.json').write_text(json.dumps(dict(scores=scores,pairs=pairs,changed_demo_choices=different,baseline_exact_episodes=70,
        cases=sha256((out/'cases.csv').read_bytes()).hexdigest()),indent=2));print(scores,different)
if __name__=='__main__':main(Path(sys.argv[1]))
