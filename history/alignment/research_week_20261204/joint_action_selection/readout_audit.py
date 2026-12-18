"""Measure clean action headroom and the information used to select a candidate."""
import csv
from pathlib import Path
import numpy as np
from .fit import HERE,load_weights,read,sha,save_csv
from .model import ARMS,inputs,pick,distance

def main():
    out=HERE/'results'
    p=read(out/'completed.json')
    assert p['weights']==sha(out/'scorers.npz')
    fitted=load_weights(out/'scorers.npz')
    with (out/'windows.csv').open() as f: fixed={(int(r['task']),int(r['episode']),int(r['frame']),r['arm']):r for r in csv.DictReader(f)}
    samples=[]
    for path,h in p['source'].items():
        t=int(Path(path).stem.split('_')[-1]);assert sha(path)==h
        with np.load(path) as d:
            for i in np.flatnonzero(~d['train']):
                draws=d['draws'][i];exp=d['expert'][i];center=np.median(draws,axis=0)
                losses=distance(draws,exp);choices={};pred_errors={}
                for arm in ARMS:
                    x=inputs(d['pose'][i],d['block'][i],center,None if arm=='state_only' else d['visual'][i])
                    q=fitted[t,arm];j,_=pick(q,draws,x)
                    pred=(q['out']+((x-q['mean'])/q['scale'])@q['weight']).reshape(8,7)+center
                    pred[:,6]=np.clip(pred[:,6],0,1)
                    pred_errors[arm]=distance(pred,exp)
                    choices[arm]=j
                    fixedrow=fixed[t,d['episode'][i],d['frame'][i],arm]
                    assert int(fixedrow['index'])==j and np.isclose(float(fixedrow['joint']),losses[j])
                samples.append(dict(task=t,episode=int(d['episode'][i]),frame=int(d['frame'][i]),block=int(d['block'][i]),
                    oracle_gain=float(losses[0]-losses.min()),loss_span=float(losses.max()-losses.min()),
                    close_variation=bool(np.any(draws[:,:,6]!=draws[0,:,6])),oracle_choice=int(losses.argmin()),
                    dino_oracle=bool(np.isclose(losses[choices['dino']],losses.min(),atol=1e-12,rtol=0)),
                    dino_state_differ=choices['dino']!=choices['state_only'],dino_shuffled_differ=choices['dino']!=choices['dino_shuffled'],
                    dino_minus_state=losses[choices['dino']]-losses[choices['state_only']],
                    dino_minus_shuffled=losses[choices['dino']]-losses[choices['dino_shuffled']],
                    dino_minus_native=losses[choices['dino']]-losses[0],
                    dino_pred_error=pred_errors['dino'],state_pred_error=pred_errors['state_only'],shuffled_pred_error=pred_errors['dino_shuffled']))
    assert len(samples)==210
    save_csv(out/'choice_headroom.csv',samples)
    rows=[]
    for b in ['all',0,1,2]:
        data=[r for r in samples if b=='all' or r['block']==b]
        values={k:sum(r[k] for r in data) for k in ('close_variation','dino_oracle','dino_state_differ','dino_shuffled_differ')}
        values.update({k:np.mean([r[k] for r in data]) for k in ('oracle_gain','loss_span','dino_minus_state','dino_minus_shuffled','dino_minus_native',
                                                                   'dino_pred_error','state_pred_error','shuffled_pred_error')})
        rows.append(dict(block=b,n=len(data),**values))
    save_csv(out/'headroom_summary.csv',rows)
    dd=[]
    for metric in ('dino_minus_native','dino_minus_state','dino_minus_shuffled'):
        task=np.array([np.mean([r[metric] for r in samples if r['task']==t]) for t in range(10)])
        episodes=[np.mean([r[metric] for r in samples if r['episode']==e]) for e in sorted({r['episode'] for r in samples})]
        ci=np.quantile(np.random.default_rng(777).choice(task,(20000,10)).mean(1),[.025,.975])
        dd.append(dict(metric=metric,episodes_improved=np.sum(np.array(episodes)<0),episodes_tied=np.sum(np.array(episodes)==0),episodes=len(episodes),
                       mean=np.mean(episodes),task_equal=task.mean(),low=ci[0],high=ci[1]))
    save_csv(out/'choice_paired.csv',dd)
    print(rows[0])
if __name__=='__main__':main()
