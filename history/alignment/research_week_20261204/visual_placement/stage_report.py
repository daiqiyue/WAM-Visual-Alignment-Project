import json,csv,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def main(out):
    new=[r for i in range(10) for r in read(out/f'task_{i}/cases.csv')]
    old=read(HERE.parent/'after_grasp/physics_7557500/cases.csv')
    assert len(new)==len({r['case'] for r in new})==40 and len(old)==80
    for r in old:r['policy']='v184' if r['arm']=='native' else 'short_dino'
    for r in new:r['policy']='placement_dino'
    rows=old+new;groups={}
    for a in ('v184','short_dino','placement_dino'):
        groups[a]={}
        for c in ('Clean','Light Conditions','Background Textures','Sensor Noise','OOD'):
            sub=[r for r in rows if r['policy']==a and (r['category']!='Clean' if c=='OOD' else r['category']==c)]
            groups[a][c]=dict(n=len(sub),grasp=sum(r['first_grasp']!='' for r in sub),placed=sum(int(r['first_placement_final']) for r in sub),complete=sum(int(r['success']) for r in sub))
    (out/'verified.json').write_text(json.dumps(groups,indent=2))
    fields=['case','category','task','policy','target','first_grasp','first_placement','first_placement_ever','first_placement_final','success','steps','actions','predicates','objects']
    with (out/'cases.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    print({a:groups[a]['OOD'] for a in groups})
if __name__=='__main__':main(Path(sys.argv[1]))
