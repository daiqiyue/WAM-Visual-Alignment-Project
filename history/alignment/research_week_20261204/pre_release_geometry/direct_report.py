import csv,json
from pathlib import Path
from hashlib import sha256
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return sha256(p.read_bytes()).hexdigest()
def main():
    out=HERE/'results';out.mkdir(exist_ok=True);assets={};rows=[]
    for p in sorted(HERE.glob('direct_*/completed.json')):
        done=read(p);assert done['lock']==sha(HERE/'development_lock.json')
        for r in done['rows']:
            d=p.parent/'anchor'/r['case'];assert read(d/'verified.json')==r
            for f,k in [('actions.npy','actions'),('initial_sim_state.npy','initial'),('metadata.json','metadata')]:
                assert sha(d/f)==r[k]
                if f.endswith('.npy'):assets[str(d/f)]=r[k]
            m=read(d/'metadata.json');assert m['status']=='completed' and m['steps']==r['steps'] and bool(m['success'])==bool(r['success'])
            rows.append(dict(case=r['case'],category=r['category'],task=r['task'],source=r['source'],native=r['native'],base=r['base'],
                anchor=r['success'],active_chunks=len(r['active_chunks']),different=int(r['actions']!=r['base_actions']),steps=r['steps']))
    assert len(rows)==len({v['case'] for v in rows})==40 and len(assets)==80
    scores={}
    for cat in ('Clean','Light Conditions','Background Textures','Sensor Noise','OOD'):
        q=[r for r in rows if (r['category']!='Clean' if cat=='OOD' else r['category']==cat)]
        scores[cat]=dict(n=len(q),**{a:sum(v[a] for v in q) for a in ('native','base','anchor','different')},
             active=sum(v['active_chunks']>0 for v in q),gains=[r['case'] for r in q if r['anchor']>r['base']],
             losses=[r['case'] for r in q if r['anchor']<r['base']])
    with (out/'cases.csv').open('w') as f:
        d=csv.DictWriter(f,fieldnames=list(rows[0]));d.writeheader();d.writerows(rows)
    eligible=(scores['Clean']['anchor']>=9 and scores['OOD']['anchor']>=24 and scores['OOD']['anchor']>scores['OOD']['base'])
    (out/'verified.json').write_text(json.dumps(dict(scores=scores,expand=eligible,assets=assets,cases=sha(out/'cases.csv')),indent=2))
    print(scores,eligible)
if __name__=='__main__':main()
