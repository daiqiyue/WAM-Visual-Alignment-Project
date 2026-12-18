import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_bytes())
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def classify(r):
    if int(r['success']):return 'complete'
    if not int(r['first_placement_ever']):return 'first_placement_never_reached'
    if not int(r['first_placement_final']):return 'first_placement_reached_then_lost'
    return 'first_placement_retained_other_goals_missing'
def run(out):
    rr=[r for t in range(10) for r in table(out/f'task_{t}/cases.csv')]
    assert len(rr)==len(set((r['case'],r['arm']) for r in rr))==80
    for r in rr:r['endpoint_class']=classify(r)
    write(out/'cases.csv',rr)
    subset=read(HERE.parent/'initial_visual_grasp/results/stage_review.json')['failed_after_early_grasp']
    assert len(set(subset))==12
    keys={(r['case'],r['arm']):r for r in rr}
    pairs=[]
    for cid in subset:
        r=keys[cid,'dino'];p=keys[cid,'native']
        assert r['category']!='Clean' and r['success']=='0' and r['first_grasp']!=''
        assert int(r['first_grasp'])<=int(r['matched_handoff'])
        state=json.loads(r['predicates']);held=r['first_placement']
        missing=[k for k,v in state.items() if not v['at_end']]
        pairs.append(dict(case=cid,task=r['task'],category=r['category'],dino_class=r['endpoint_class'],native_class=p['endpoint_class'],
                          placement=held,first_true=state[held]['first'],missing_at_end=' | '.join(missing)))
    write(out/'registered_failures.csv',pairs)
    counts=Counter(r['dino_class'] for r in pairs)
    aggregate={}
    for a in ('native','dino'):
        group=[r for r in rr if r['arm']==a and r['category']!='Clean'];assert len(group)==30
        aggregate[a]=dict(first_acquired=sum(r['first_grasp']!='' for r in group),first_placed_ever=sum(int(r['first_placement_ever']) for r in group),
            first_placed_final=sum(int(r['first_placement_final']) for r in group),completed=sum(int(r['success']) for r in group))
    (out/'verified.json').write_text(json.dumps(dict(counts=counts,aggregate=aggregate,cases=digest(out/'cases.csv'),
        registered_failures=digest(out/'registered_failures.csv'),protocol=digest(HERE/'protocol.md')),indent=2))
    print(counts,aggregate)
if __name__=='__main__':run(Path(sys.argv[1]))
