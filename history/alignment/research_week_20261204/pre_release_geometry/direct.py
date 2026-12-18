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
from research_week_20261204.scene_retrieval_alignment.rank import posterior
from research_week_20261204.scene_retrieval_alignment.fit import W,V
from .control import HERE,load_events,at_chunk,chunk as release_chunk
from research_week_20261204.scene_visual.validate import load
from research_week_20261204.scene_registered_demo.run import choose,displacement

ARMS=('anchor',)
CATEGORIES=('Clean','Light Conditions','Background Textures','Sensor Noise')

from research_week_20261204.scene_visual.commands import commands

class ApproachPolicy(Policy):
    def __init__(self,ext,coeff,g,bank,names):
        super().__init__(ext.rt)
        self.ext=ext;self.coeff=coeff;self.cal=g;self.bank=bank;self.names=names
    def reset(self):
        self.selected=None;self.shifts=None;self.loc_ms=None;self.trace=[]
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
            imgs=[np.asarray(Image.fromarray(x).resize((128,128),Image.Resampling.BOX)) for x in (current.image,current.wrist_image)]
            obs=CurrentObservation(*imgs,current.proprio,current.instruction)
            grid=(teacher_grid(self.ext.teacher,obs,self.ext.dino_proj)@self.ext.dino_out).reshape(2,14,14,32).cpu().numpy()
            self.target, directions=posterior(grid,current.proprio,self.cal[current.instruction]['geometry'],self.coeff[str(t)])
            selection=self.target
            torch.cuda.synchronize();self.loc_ms=1000*(time.perf_counter()-loc)
            self.initial_pose=np.asarray(current.proprio,dtype=float).copy()
            self.selected=choose(self.bank[t],self.initial_pose,selection)
            self.events=self.training_events[t].get(str(self.selected['e']),[])
            self.active=[]
            self.shifts=displacement(self.selected['pose'][:,:3],np.vstack([self.selected['pose'][0,:3],self.selected['points']]),np.vstack([self.initial_pose[:3],self.target]))
        total=len(self.selected['cmd'])
        if k>=total:
            result=super().action(current,seed)
            self.trace.append(dict(k=k,skill_commands=0,sha=array_hash(result),native_seed=seed+chunk))
            return result
        event=at_chunk(self.events,k)
        if event is not None:self.active.append(k)
        raw=release_chunk(self.selected,self.shifts,current.proprio,k,self.target,'anchor',event)
        if len(raw)<8:
            val=self.runtime.predict_action(current,seed+chunk).copy()
            val[:len(raw)]=raw
        else:val=raw.astype(np.float64)
        self.calls+=1;torch.cuda.synchronize();self.latencies.append(time.perf_counter()-begin)
        self.trace.append(dict(k=k,skill_commands=len(raw),sha=array_hash(val),native_seed=(seed+chunk if len(raw)<8 else None)))
        return val

@torch.no_grad()
def main(n):
    cat=CATEGORIES[n];alloc=live_allocation();gate,=HERE.glob('bank_*/verified.json')
    assert read(gate)['protocol']==sha(HERE/'protocol.md')
    lock=read(HERE/'development_lock.json')
    assert all(sha(f)==v for f,v in lock['sources'].items())
    fit,=V.glob('GPU_*/verified.json');coeff=fit.parent/'models.json'
    assert sha(coeff)==read(fit)['assets'][str(coeff)]
    controls=read(W/'motion_direct/lock.json');cases=[c for c in controls['cases'] if c['category']==cat];assert len(cases)==10
    ref={r['case_id']:r for r in read(ALIGN/'v184_query_free_wrist_policy/development/summary.json')['rows'] if r['arm']=='query_free_wrist_alignment'}
    assert checked_renderer(CONTRACT)['identity_sha256']==read(ALIGN/'v184_query_free_wrist_policy/development/plan.json')['renderer']
    out=HERE/('direct_'+alloc['JobId']);out.mkdir()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    with TemporaryDirectory() as tmp:
        ext=Extractor(Path(tmp)/'rt');assert ext.point['receipt']['sha256']==controls['checkpoint_sha256']
        cal=read(ALIGN/'v142_projected_grasp/completed.json')['camera_calibration']
        names=read(W/'motion_direct/clean_motion_weights.json')['instruction_map']
        models=read(coeff);bank={}
        for t in range(10):
            receipt,bank[t]=load(t)
            assert receipt['names']==[item['name'] for item in models[str(t)]]
        policy=ApproachPolicy(ext,models,cal,bank,names)
        policy.training_events={t:load_events(t) for t in range(10)}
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
                    row=dict(case=cid,task=c['task_index'],arm=a,category=cat,source=policy.selected['e'],scene_xyz=policy.target.tolist(),
                        horizon=horizon,steps=len(actual),success=int(result['success']),native=int(r['success']),loc_ms=policy.loc_ms,
                        metadata=sha(folder/'metadata.json'),actions=sha(folder/'actions.npy'),initial=sha(folder/'initial_sim_state.npy'),anchor=r['metadata_sha256'])
                    matched,=(W/'scene_retrieval_alignment').glob(f'direct_*/base/{cid}/verified.json')
                    gold=read(matched)
                    assert sha(matched.parent/'actions.npy')==gold['actions']
                    assert [row[key] for key in ('source','initial','scene_xyz')]==[gold[key] for key in ('source','initial','scene_xyz')]
                    if not policy.active:assert row['actions']==gold['actions'] and row['success']==gold['success']
                    row.update(base=gold['success'],base_actions=gold['actions'],active_chunks=policy.active,matched=sha(matched))
                    (folder/'verified.json').write_text(json.dumps(row));rows.append(row);print('verified',a,cid,flush=True)
            ext.verify()
        finally:
            if proc.is_alive():parent.send(('stop',))
            parent.close();proc.join(timeout=12)
            if proc.is_alive():proc.terminate();proc.join()
    assert len(rows)==10
    (out/'completed.json').write_text(json.dumps(dict(job=alloc['JobId'],rows=rows,gate=sha(gate),coeff=sha(coeff),lock=sha(HERE/'development_lock.json'))))
if __name__=='__main__':main(int(sys.argv[1]))
