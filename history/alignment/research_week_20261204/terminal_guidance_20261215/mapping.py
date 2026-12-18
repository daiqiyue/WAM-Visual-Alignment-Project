from joint import *
import re
def main():
    check()
    confirm('previous.json')
    cfg=load0('calibration.json');tr=old.npget('training_targets.npz')
    lib=old.read(old.Y/'library.json');cam=old.read('camera.json')
    assert old.sha('training_targets.npz')==old.read('inputs.json')['hashes']['training_targets.npz']
    repo=old.W/'alignment'
    trace=repo/'v149_background_contact_replay/replay.py'
    geom=repo/'vendor/LIBERO-plus/libero/libero/envs/object_states/base_object_states.py'
    assert 'data.body_xpos' in trace.read_text() and 'data.body_xpos'in geom.read_text()
    plan=read('panel.json');base=read('baseline.json')['records']
    files=[G/'panel.json',G/'baseline.json',Z/'training_targets.npz',Z/'camera.json',old.Y/'library.json',trace,geom,'mapping.py','location_plan.md','calibration.json','reference.npz']
    bytask={}
    for t in T:
        info=lib[str(t)];ids=cam[str(t)]['train']
        root=old.J/'scene_visual/bank_7557976'/f'task_{t}'/'verified.json'
        files.append(root)
        assert ids==info['train']==read(root)['train_ids']and info['names']==read(root)['names']
        order,=set(int(tr[f'e{e}_order'])for e in ids)
        names=[info['names'][i]for i,k in info['targets'][::1-2*order]]
        mean=np.stack([tr[f'e{e}_target'][::2]for e in ids]).mean(0)
        wrist=np.array(cfg['params'][str(t)]['xyz'])[::2,:2]
        bytask[t]=dict(order=order,names=names,train=len(ids),object_mean=mean,offset=wrist-mean)
    rc={}
    with np.load(F/'reference.npz',allow_pickle=False)as src:
        for p in plan['cases']:
            c=p['case_id'];t=p['train_id'];z=bytask[t]
            b=Path(p['virtual_bddl']);files.append(b)
            segment=b.read_text().split('(:goal')[1]
            goals=re.findall(r'\(\s*(In|On|Turnon)\s+(\w+)',segment,flags=re.I)
            names=list(dict.fromkeys(y for _,y in goals))
            pos=src[c+'_positions'][0]
            assert len(names)==len(pos)==len(goals)==len(base[c]['goals'])and len(goals)in (2,3),(c,goals,names,pos.shape)
            assert set(names[:2])==set(z['names'])
            if len(names)==3:assert names[2]=='flat_stove_1'
            assert len(base[c]['goals'])==len(goals)
            rc[c]=dict(task=t,subjects=names,slots=[names.index(n)for n in z['names']],goals=base[c]['goals'],bddl=sha(b))
    assert len(rc)==72
    put('roles.json',dict(job=job(),cases=rc,bytask=bytask,files=keys(files)))
    print('PASS mapped 72 initial states, 144 pickup sites',[(i,z['names'])for i,z in bytask.items()])
if __name__=='__main__':main()
