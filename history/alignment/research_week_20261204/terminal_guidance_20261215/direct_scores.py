"""A direct cross-tabulation from the checksummed action stream, independent of replay tables."""
from joint import *
from core import linesof
from estimates import compute
check();plan=confirm('frozen.json')
r={x['case']:x for x in data('third_all_pairs.csv')}
tags=['pilot',*map(str,range(71))]
out=[]
for i,tag in enumerate(tags):
    ticket=confirm(f'done_{tag}.json')
    c=ticket['case']
    assert c==(plan['pilot']if i==0 else plan['groups'][i-1])[0]
    obj={k:r[c][k]for k in ['case','state','task','view','N']}
    for v,x in linesof(F/f'actions_{tag}.bin'):
        assert c==v['case'] and v['arm']not in obj and v['initial']==obj['state']and v['executed']==digest(x)
        assert len(x)==v['steps']and v['lock']==hh('frozen.json')
        obj[v['arm']]=int(v['success'])
    assert len(obj)==9
    out.append(obj)
counts,effects,swaps=compute(out)
for p in counts[:4]:print(p)
for p in effects:
    if p['task']=='all'and p['view']=='edited':print(p)
print('PASS stream crosscheck',len(out),hashlib.sha256(json.dumps([{k:str(v)for k,v in x.items()}for x in counts],sort_keys=True).encode()).hexdigest())
