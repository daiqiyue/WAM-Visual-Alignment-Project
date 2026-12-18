import json
import multiprocessing as mp
import sys,time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from research_week_20261204.joint_action_selection.deploy import (Policy,run_trial,CurrentObservation,array_hash,
    checked_renderer,CONTRACT,numerical_renderer,live_allocation,read,sha,ALIGN)
from research_week_20261204.local_grasp_likelihood.run import Extractor,teacher_grid
from research_week_20261204.local_grasp_likelihood.geometry import project,sample_grid,predict
from .fit import HERE,W,SRC

ARMS=('prior','dino','dino_shuffled')
CATEGORIES=('Clean','Light Conditions','Background Textures','Sensor Noise')

def load_bank(t):
    p=SRC/f'task_{t}'/'library.npz'
    assert sha(p)==read(p.parent/'verified.json')['bank']
    bank=[]
    with np.load(p,allow_pickle=False) as arr:
        for k in arr.files:
            if k.endswith('_point'):
                prefix=k.split('_')[0]
                bank.append(dict(e=int(prefix[1:]),point=arr[k],pose=arr[prefix+'_pose'],cmd=arr[prefix+'_cmd'],contact=int(arr[prefix+'_contact'])))
    assert len(bank)==read(p.parent/'verified.json')['train']
    return bank

def estimate(ext,current,coeff,calibration,method):
    if method=='prior':return np.array(coeff['arithmetic_mean'])
    imgs=[np.array(Image.fromarray(x).resize((128,128),Image.Resampling.BOX)) for x in (current.image,current.wrist_image)]
    obs=CurrentObservation(*imgs,current.proprio,current.instruction)
    grid=(teacher_grid(ext.teacher,obs,ext.dino_proj)@ext.dino_out).reshape(2,14,14,32).cpu().numpy()
    points=np.asarray(coeff['points']);parts=[]
    for i,camera in enumerate(('external','wrist')):
        uv,seen=project(points,current.proprio,calibration,camera)
        parts.append(sample_grid(grid[i],uv,seen))
    x=np.column_stack(parts)
    return predict(x,np.array(coeff['prior']),coeff[method])@points

def choose(bank,start,estimate):
    def distance(b):
        relative=(start[:3]-estimate)-(b['pose'][0,:3]-b['point'])
        rot=(Rotation.from_rotvec(start[3:6])*Rotation.from_rotvec(b['pose'][0,3:6]).inv()).magnitude()
        return relative@relative+(.10*rot)**2
    return min(bank,key=distance)

def block(source,initial,now,estimate,k):
    rp=source['pose'][k];fraction=min(1,k/source['contact'])
    shift=(1-fraction)*(initial[:3]-source['pose'][0,:3])+fraction*(estimate-source['point'])
    rot=(Rotation.from_rotvec(rp[3:6])*Rotation.from_rotvec(now[3:6]).inv()).as_rotvec()
    correction=np.clip(.25*np.r_[(rp[:3]+shift-now[:3])/.05,rot/.5],-.4,.4)
    raw=source['cmd'][k:k+8].copy()
    raw[:,:6]=np.clip(raw[:,:6]+correction,-1,1)
    assert np.isin(raw[:,6],[-1,1]).all()
    raw[:,6]=raw[:,6]<0
    return raw

class ApproachPolicy(Policy):
    def __init__(self,ext,coeff,g,bank,names):
        super().__init__(ext.rt)
        self.ext=ext;self.coeff=coeff;self.cal=g;self.bank=bank;self.names=names
    def reset(self):
        self.selected=None;self.loc_ms=None;self.trace=[]
        return super().reset()
    def action(self,current,seed):
        chunk=self.calls;k=8*chunk
        assert seed==7
        torch.cuda.synchronize();begin=time.perf_counter()
        if chunk==0:
            assert dict(zip(('image_sha256','wrist_sha256','proprio_sha256'),map(array_hash,(current.image,current.wrist_image,current.proprio))),instruction=current.instruction)==self.start
            assert array_hash(np.load(self.dest/'initial_sim_state.npy'))==self.physics and read(self.dest/'raw_initial_state_guard.json')['canonical_float64_sha256']==self.raw
            native=self.runtime.predict_action(current,seed);assert array_hash(native)==self.first_native
            t=self.names[current.instruction]
            torch.cuda.synchronize();loc=time.perf_counter()
            self.target=estimate(self.ext,current,self.coeff[str(t)],self.cal[current.instruction]['geometry'],self.arm)
            torch.cuda.synchronize();self.loc_ms=1000*(time.perf_counter()-loc)
            self.initial_pose=np.asarray(current.proprio,dtype=float).copy()
            self.selected=choose(self.bank[t],self.initial_pose,self.target)
        total=len(self.selected['cmd'])
        if k>=total:
            result=super().action(current,seed)
            self.trace.append(dict(k=k,skill_commands=0,sha=array_hash(result),native_seed=seed+chunk))
            return result
        raw=block(self.selected,self.initial_pose,current.proprio,self.target,k)
        if len(raw)<8:
            val=self.runtime.predict_action(current,seed+chunk).copy()
            val[:len(raw)]=raw
        else:val=raw.astype(np.float64)
        self.calls+=1;torch.cuda.synchronize();self.latencies.append(time.perf_counter()-begin)
        self.trace.append(dict(k=k,skill_commands=len(raw),sha=array_hash(val),native_seed=(seed+chunk if len(raw)<8 else None)))
        return val

@torch.no_grad()
def main(n):
    cat=CATEGORIES[n];alloc=live_allocation();gate,=HERE.glob('CPU_*/verified.json')
    assert read(gate)['eligible']
    lock=read(HERE/'development_lock.json')
    assert all(sha(f)==v for f,v in lock['sources'].items())
    fit,=HERE.glob('GPU_*/verified.json');coeff=fit.parent/'coefficients.json'
    assert sha(coeff)==read(fit)['coefficients']
    controls=read(W/'motion_direct/lock.json');cases=[c for c in controls['cases'] if c['category']==cat];assert len(cases)==10
    ref={r['case_id']:r for r in read(ALIGN/'v184_query_free_wrist_policy/development/summary.json')['rows'] if r['arm']=='query_free_wrist_alignment'}
    assert checked_renderer(CONTRACT)['identity_sha256']==read(ALIGN/'v184_query_free_wrist_policy/development/plan.json')['renderer']
    out=HERE/('direct_'+alloc['JobId']);out.mkdir()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    with TemporaryDirectory() as tmp:
        ext=Extractor(Path(tmp)/'rt');assert ext.point['receipt']['sha256']==controls['checkpoint_sha256']
        cal=read(ALIGN/'v142_projected_grasp/completed.json')['camera_calibration']
        names=read(W/'motion_direct/clean_motion_weights.json')['instruction_map']
        policy=ApproachPolicy(ext,read(coeff),cal,{t:load_bank(t) for t in range(10)},names)
        ctx=mp.get_context('spawn');parent,child=ctx.Pipe();proc=ctx.Process(target=numerical_renderer,args=(child,cases[0]['suite'],str(out),ext.rt.mode))
        proc.start();child.close();rows=[]
        try:
            for c in cases:
                cid=c['case_id'];r=ref[cid];old=Path(r['metadata']).parent
                assert sha(old/'metadata.json')==r['metadata_sha256'] and sha(old/'actions.npy')==r['executed_action_array_sha256'] and r['policy_seed']==7
                policy.start=read(old/'first_input.json');policy.raw=read(old/'raw_initial_state_guard.json')['canonical_float64_sha256']
                policy.physics=array_hash(np.load(old/'initial_sim_state.npy'));policy.first_native=json.loads((old/'action_trace.jsonl').read_text().splitlines()[0])['action_sha256']
                for a in ARMS:
                    folder=out/a/cid;folder.mkdir(parents=True);policy.dest=folder;policy.arm=a
                    result=run_trial(policy,proc,parent,c['spec'],folder)
                    assert result['status']=='completed' and result['success'] is not None
                    actual=np.load(folder/'actions.npy');trace=[json.loads(x) for x in (folder/'action_trace.jsonl').read_text().splitlines()]
                    assert [q['sha'] for q in policy.trace]==[q['action_sha256'] for q in trace]
                    horizon=len(policy.selected['cmd'])
                    assert sum(min(q['skill_commands'],len(actual)-q['k']) for q in policy.trace)==min(horizon,len(actual))
                    row=dict(case=cid,task=c['task_index'],arm=a,category=cat,source=policy.selected['e'],target_xyz=policy.target.tolist(),
                        horizon=horizon,steps=len(actual),success=int(result['success']),native=int(r['success']),loc_ms=policy.loc_ms,
                        metadata=sha(folder/'metadata.json'),actions=sha(folder/'actions.npy'),initial=sha(folder/'initial_sim_state.npy'),anchor=r['metadata_sha256'])
                    (folder/'verified.json').write_text(json.dumps(row));rows.append(row);print('verified',a,cid,flush=True)
            ext.verify()
        finally:
            if proc.is_alive():parent.send(('stop',))
            parent.close();proc.join(timeout=12)
            if proc.is_alive():proc.terminate();proc.join()
    assert len(rows)==30
    (out/'completed.json').write_text(json.dumps(dict(job=alloc['JobId'],rows=rows,gate=sha(gate),coeff=sha(coeff),lock=sha(HERE/'development_lock.json'))))
if __name__=='__main__':main(int(sys.argv[1]))
