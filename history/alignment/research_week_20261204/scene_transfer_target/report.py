import csv,json,sys
from pathlib import Path
import numpy as np
def main(out):
    donors=[]
    for p in sorted(out.glob('task_*/donors.csv')):
        with p.open() as f:donors.extend(csv.DictReader(f))
    eids=sorted({int(r['e']) for r in donors});assert len(eids)==70
    pairs=[];episodes=[]
    for e in eids:
        cells=[r for r in donors if int(r['e'])==e]
        informative=[]
        for good in (r for r in cells if r['success']=='1'):
            for bad in (r for r in cells if r['success']=='0'):
                row=dict(task=good['task'],episode=e,good=good['donor'],bad=bad['donor'])
                for a in ('action_dist','geometry_dist'):
                    d=float(bad[a])-float(good[a])
                    row[a]=.5 if abs(d)<=1e-12 else float(d>0)
                informative.append(row)
        pairs.extend(informative)
        if informative:
            episodes.append(dict(task=cells[0]['task'],episode=e,n=len(informative),
                **{a:np.mean([r[a] for r in informative]) for a in ('action_dist','geometry_dist')}))
    assert episodes
    for name,rows in [('donors',donors),('informative_pairs',pairs),('episodes',episodes)]:
        with (out/(name+'.csv')).open('x') as f:
            d=csv.DictWriter(f,fieldnames=list(rows[0]));d.writeheader();d.writerows(rows)
    a,g=[np.mean([r[k] for r in episodes]) for k in ('action_dist','geometry_dist')]
    result=dict(episodes=70,unique_donor_trials=len(donors),informative_episodes=len(episodes),informative_pairs=len(pairs),
                informative_tasks=len({r['task'] for r in episodes}),action_concordance=a,geometry_concordance=g,
                eligible=bool(len(episodes)>=12 and a>=.65 and a-g>=.10))
    (out/'verified.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main(Path(sys.argv[1]))
