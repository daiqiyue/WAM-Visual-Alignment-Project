import csv,json,sys
from pathlib import Path
from hashlib import sha256
import numpy as np
def run(out):
    rows=[json.loads(line) for t in range(10) for line in (out/f'task_{t}/audit.jsonl').read_text().splitlines()]
    by={(v['episode'],v['arm']):v for v in rows}
    ids=sorted({e for e,a in by});arms=('base','anchor','oracle')
    assert len(by)==len(rows)==210 and len(ids)==70
    for e in ids:
        assert len({by[e,a]['source'] for a in arms})==1
    scores={};common=set.intersection(*[{(e,k) for e in ids for k in by[e,a]['release']} for a in arms])
    matched=sorted(common)
    for a in arms:
        changes={e:by[e,a]['success']-by[e,'base']['success'] for e in ids}
        records=[by[e,a]['release'][k] for e,k in matched]
        scores[a]=dict(whole=sum(by[e,a]['success'] for e in ids),active_starts=sum(by[e,a]['active']>0 for e in ids),
            changed_actions=sum(by[e,a]['commands']!=by[e,'base']['commands'] for e in ids),
            reached_releases=sum(len(by[e,a]['release']) for e in ids),matched_mean_xy_error_cm=np.mean([v['error_cm'] for v in records]),
            gains=[e for e in ids if changes[e]>0],losses=[e for e in ids if changes[e]<0])
    for e in ids:
        for a in ('anchor','oracle'):
            if by[e,a]['active']==0:assert by[e,a]['commands']==by[e,'base']['commands']
    paired16=[(e,k) for e,k in matched if all('placed16' in by[e,a]['release'][k] for a in arms)]
    cols=['episode','release','donor']+list(arms);outrows=[]
    for e,k in matched:
        row=dict(episode=e,release=k,donor=by[e,'base']['source'])
        for a in arms:row[a]=by[e,a]['release'][k]['error_cm']
        outrows.append(row)
    with (out/'paired_releases.csv').open('x') as f:
        d=csv.DictWriter(f,fieldnames=cols);d.writeheader();d.writerows(outrows)
    for a in arms:scores[a]['placed_at16_paired']=sum(by[e,a]['release'][k]['placed16'] for e,k in paired16)
    eligible=scores['oracle']['whole']>=scores['anchor']['whole']+2 and scores['oracle']['matched_mean_xy_error_cm']<scores['anchor']['matched_mean_xy_error_cm']
    result=dict(episodes=len(ids),matched_releases=len(matched),matched_at16=len(paired16),scores=scores,
                moving_object_fit_eligible=bool(eligible),pairs_sha256=sha256((out/'paired_releases.csv').read_bytes()).hexdigest())
    (out/'verified.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':run(Path(sys.argv[1]))
