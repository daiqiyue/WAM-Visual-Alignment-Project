"""Recover the JSON receipt without updating weights or rewriting original scores."""
import csv
import json
from pathlib import Path
import numpy as np
from .fit import HERE,read,sha
from .model import ARMS,inputs,command,error

def main():
    out=HERE/'results'
    files=sorted(HERE.glob('GPU_*/completed.json'),key=lambda p:read(p)['part'])
    assert len(files)==5
    source={}
    chunks=[]
    for p in files:
        proof=read(p)
        f=proof['file']
        assert sha(f)==proof['sha256'] and sha(HERE/'protocol.md')==proof['protocol']
        source[f]=proof['sha256']
        with np.load(f) as d:chunks.append(dict(d))
    ds={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    with (out/'validation_windows.csv').open() as f:old={(r['arm'],int(r['episode']),int(r['frame'])):r for r in csv.DictReader(f)}
    with (out/'summary.csv').open() as f:summary=list(csv.DictReader(f))
    assert len(old)==4*1179
    tr=ds['train'];ep=ds['episode']
    assert tr.sum()==5171 and (~tr).sum()==1179
    assert len(np.unique(ep[tr]))==308 and len(np.unique(ep[~tr]))==71 and set(ep[tr]).isdisjoint(ep[~tr])
    x=inputs(ds['task'],ds['pose'],ds['native'],ds['input'])
    weights=out/'weights.npz';joint={}
    with np.load(weights) as ck:
        for a in ('native',*ARMS):
            if a=='native':
                pred=ds['native']
            else:
                params={k[len(a)+1:]:ck[k] for k in ck if k.startswith(a+'_')}
                pred,_=command(params,x,ds['native'])
            errors=error(pred,ds['expert'])
            for i in np.flatnonzero(~tr):
                row=old[a,ep[i],ds['frame'][i]]
                np.testing.assert_allclose(errors[i,:3],[float(row[k]) for k in ('joint','translation','rotation')],rtol=1e-6,atol=1e-9)
                assert int(round(errors[i,3]*8))==int(row['grip'])
            mean=float(np.mean([errors[(~tr)&(ep==j),0].mean() for j in np.unique(ep[~tr])]))
            saved=next(r for r in summary if r['split']=='validation' and r['arm']==a)
            np.testing.assert_allclose(mean,float(saved['joint']),rtol=1e-6)
            joint[a]=mean
    eligible=all(joint['future_change']<joint[k] for k in ('native','action_only','shuffled_change'))
    assert not (out/'completed.json').exists()
    (out/'completed.json').write_text(json.dumps(dict(verified=True,sources=source,weights=sha(weights),model=sha(HERE/'model.py'),
        fit_at_execution=sha(HERE/'fit_receipt_recovery/fit_at_7554942.py'),fit=sha(HERE/'fit.py'),verification=sha(__file__),
        training=5171,validation=1179,held_episodes=71,verified_restored_actions=3*len(ep),eligible=eligible,joint=joint,
        protocol=sha(HERE/'protocol.md'),optimizer_updates_during_receipt_recovery=0),indent=2))
    print('audited original weights and all held rows',joint,eligible)
if __name__=='__main__':main()
