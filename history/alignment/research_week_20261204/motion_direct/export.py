"""Recover the clean calibration and verify the portable policy on every offline window."""
from pathlib import Path
import csv,json
import numpy as np
from research_week_20261204.next_hand_supervision.run import hand,ridge,read,digest

HERE=Path(__file__).resolve().parent
W=HERE.parent
ALIGN=W.parent

def encode(x,y):
    mu=x.mean(0);s=np.maximum(x.std(0),.04);z=(x-mu)/s
    beta=np.linalg.solve(z@z.T+len(x)*.7*np.eye(len(x)),y-y.mean(0))
    return dict(mean=mu.tolist(),scale=s.tolist(),out=y.mean(0).tolist(),weight=(z.T@beta).tolist())

def command(body,arm,t,pose,native,position=None):
    p=body['tasks'][str(t)][arm]
    feat=np.r_[pose,native[:4,:3].flatten()]
    if arm!='state_only':feat=np.r_[feat,100*(np.asarray(position)-pose[:3])]
    guess=np.array(p['out'])+((feat-p['mean'])/p['scale'])@p['weight']
    diff=(guess/body['scale'])@body['weights']
    act=native.copy();raw=native[:4,:3]+diff.reshape(4,3)
    act[:4,:3]=np.clip(raw,-1,1)
    assert np.array_equal(act[:,3:],native[:,3:]) and np.array_equal(act[4:],native[4:])
    return act,int(np.count_nonzero(np.abs(raw)>1))

def main():
    source=W/'grasp_relative_commands/GPU_7550443'; proof=read(source/'completed.json')
    assert digest(source/'clean_windows.json')==proof['sources']['clean_windows.json']
    expected=W/'motion_calibrated_actions/results'; receipt=read(expected/'completed.json')
    assert receipt['passed'] and digest(expected/'cases.csv')==receipt['cases_sha256']
    with (expected/'cases.csv').open() as f:ref={(int(r['episode']),r['method']):float(r['action_mae']) for r in csv.DictReader(f)}
    rec=read(source/'clean_windows.json'); actors=np.array([r['native'] for r in rec]);expert=np.array([r['expert'] for r in rec])
    states=np.array([r['state'] for r in rec]);tr=np.array([r['split']=='train' for r in rec]);ts=np.array([r['task'] for r in rec])
    ep=np.array([r['episode'] for r in rec]);frame=np.array([r['frame'] for r in rec])
    cal=read(ALIGN/'v142_projected_grasp/completed.json')['camera_calibration']
    names={r['task_index']:r['instruction'] for r in read(ALIGN.parent/'dataset_split_v3.json')['episodes'] if r['split']=='train'}
    subjects={s['episode']:s['target'] for v in read(ALIGN/'v320_contact_lead_visual_probe/plan.json')['tasks'].values() for s in v['samples']}
    label={}
    for f,h in read(ALIGN/'v318_original_grasp_events/verified.json')['sources'].items():
        assert digest(f)==h
        for r in read(f)['rows']:
            for v in r['labels']:label[r['episode'],v['target'],v['contact_step'],v['lead']]=v
    delta=[]
    for r in rec:
        e,t,f=r['episode'],r['task'],r['frame']; c=cal[names[t]]['geometry']['wrist']
        start,end=[hand(label[e,subjects[e],f+16,k]['cameras'][1],c) for k in (16,8)]
        delta.append(100*(end-start))
    delta=np.array(delta);fold=np.full(len(ep),-1)
    for t in range(10):
        it=np.flatnonzero(tr&(ts==t));fold[it[np.argsort(ep[it])]]=np.arange(len(it))%5
    base=np.c_[states,actors];x=np.c_[states,expert];req=np.empty_like(delta)
    for k in range(5):
        te=fold==k;keep=tr&~te;req[te]=delta[te]-ridge(x[keep],delta[keep],base[te])
    scale=np.maximum(np.sqrt(np.mean(req[tr]**2,axis=0)),.04);z=req[tr]/scale
    weights=np.linalg.solve(z.T@z+tr.sum()*.7*np.eye(3),z.T@(expert-actors)[tr])
    arms=('state_only','dino','dino_shuffled'); body=dict(scale=scale.tolist(),weights=weights.tolist(),tasks={},instruction_map={v:k for k,v in names.items()})
    discrepancies=[];clock_errors=[]
    for t in range(10):
        train=tr&(ts==t);valid=~tr&(ts==t);trigger=int(8*np.floor(np.median(frame[train])/8+.5))
        params=body['tasks'][str(t)]={'trigger':trigger}
        clock_errors.extend(abs(frame[valid]-trigger).tolist())
        for arm in arms:
            pos=None if arm=='state_only' else np.array([r['positions'][arm] for r in rec])
            features=base if pos is None else np.c_[base,100*(pos-states[:,:3])]
            params[arm]=encode(features[train],req[train])
            for i in np.flatnonzero(valid):
                block=np.zeros((8,7));block[:4,:3]=actors[i].reshape(4,3)
                pred,clipped=command(body,arm,t,states[i],block,None if pos is None else pos[i])
                assert not clipped
                err=np.abs(pred[:4,:3].flatten()-expert[i]).mean()
                discrepancies.append(abs(err-ref[ep[i],arm]))
    assert len(discrepancies)==210 and max(discrepancies)<1e-8
    p=HERE/'clean_motion_weights.json'
    with p.open('x') as f:json.dump(body,f)
    (HERE/'export_proof.json').write_text(json.dumps(dict(verified=210,max_error=max(discrepancies),weights=digest(p),
        heldout_trigger_absolute_steps=dict(median=np.median(clock_errors),mean=np.mean(clock_errors),within8=sum(e<=8 for e in clock_errors),
        within16=sum(e<=16 for e in clock_errors),total=len(clock_errors))),indent=2))
if __name__=='__main__':main()
