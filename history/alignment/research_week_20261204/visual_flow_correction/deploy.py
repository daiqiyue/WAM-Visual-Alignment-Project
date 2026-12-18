"""Run the qualified clean-trained velocity correction in the unmodified simulator."""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from research_week_20261204.joint_action_selection.deploy import (
    JointPolicy,Policy,run_trial,CurrentObservation,appearance,array_hash,CONTRACT,checked_renderer,
    Extractor,numerical_renderer,live_allocation,read,sha,ALIGN,WEEK)
from .sampling import flow,body,infer
from .fit import HERE

ARMS=('body','dino','shuffled')

def physical(raw,stats):
    x=raw.clip(-1,1).copy();x[:,6]=x[:,6]>=.5
    lo,hi=np.array(stats['min']),np.array(stats['max'])
    return np.where(stats['mask'],.5*(x+1)*(hi-lo)+lo,x)

class FlowPolicy(JointPolicy):
    def action(self,current,seed):
        k=self.calls
        assert seed==7
        if k==0:
            measured=dict(zip(('image_sha256','wrist_sha256','proprio_sha256'),map(array_hash,(current.image,current.wrist_image,current.proprio))),instruction=current.instruction)
            assert measured==self.start and array_hash(np.load(self.dest/'initial_sim_state.npy'))==self.physics
            assert read(self.dest/'raw_initial_state_guard.json')['canonical_float64_sha256']==self.raw
        _,active=self.gate.advance(current.proprio)
        if not active:
            emitted=Policy.action(self,current,seed)
            if self.first_change is None:assert array_hash(emitted)==self.trace[k]['action_sha256']
            return emitted
        rt=self.runtime;block=(8*k-self.gate.trigger)//8;base=seed+k
        torch.cuda.synchronize();start=time.perf_counter()
        features,_=rt.action_conditioning_pass(current,base);mem=rt.memories(features,current)
        value,_=flow(rt,current,base,mem)
        native=physical(value,rt.adapter.stats)
        if self.first_change is None:assert array_hash(native)==self.trace[k]['action_sha256']
        visual=None
        if self.arm!='body':
            imgs=[np.asarray(Image.fromarray(v).resize((128,128),Image.Resampling.BOX)) for v in (current.image,current.wrist_image)]
            visual=appearance(self.ext,CurrentObservation(*imgs,current.proprio,current.instruction))
        def change(x):return infer(self.weights,self.arm,body(self.task,current.proprio,block,x),visual)
        modified,_=flow(rt,current,base,mem,change)
        emitted=physical(modified,rt.adapter.stats)
        if self.first_change is None and not np.array_equal(emitted,native):self.first_change=8*k
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        self.calls+=1;self.latencies.append(elapsed)
        self.events.append(dict(step=8*k,block=block,base_video_seed=base,base_action_seed=base+1,
                                native=native.tolist(),emitted=emitted.tolist(),command_sha256=array_hash(emitted),seconds_including_native_audit=elapsed))
        return emitted

@torch.no_grad()
def main(category):
    allocation=live_allocation()
    lock=read(HERE/'development_lock.json')
    assert all(sha(k)==v for k,v in lock['sources'].items())
    decision=read(HERE/'validation/completed.json')
    weightsfile=HERE/'fit/weights.npz'
    assert decision['promoted'] and decision['weights']==sha(weightsfile)==read(HERE/'fit/completed.json')['weights']
    with np.load(weightsfile) as d:weights=dict(d)
    assert checked_renderer(CONTRACT)['identity_sha256']==read(ALIGN/'v184_query_free_wrist_policy/development/plan.json')['renderer']
    source=read(WEEK/'motion_direct/lock.json')
    cases=[c for c in source['cases'] if c['category']==category];assert len(cases)==10
    hist={r['case_id']:r for r in read(ALIGN/'v184_query_free_wrist_policy/development/summary.json')['rows'] if r['arm']=='query_free_wrist_alignment'}
    out=HERE/('direct_'+allocation['JobId']);out.mkdir()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    gates=read(WEEK/'causal_approach/stage_7551412/parameters.json')
    names=read(WEEK/'motion_direct/clean_motion_weights.json')['instruction_map']
    rows=[]
    with TemporaryDirectory() as tmp:
        ext=Extractor(Path(tmp)/'runtime');policy=FlowPolicy(ext,weights)
        ctx=mp.get_context('spawn');parent,child=ctx.Pipe()
        proc=ctx.Process(target=numerical_renderer,args=(child,cases[0]['suite'],str(out),ext.rt.mode))
        proc.start();child.close()
        try:
            for c in cases:
                cid=c['case_id'];ref=hist[cid];old=Path(ref['metadata']).parent
                assert ref['policy_seed']==7 and ref['checkpoint_sha256']==source['checkpoint_sha256']
                assert sha(old/'metadata.json')==ref['metadata_sha256'] and sha(old/'actions.npy')==ref['executed_action_array_sha256']
                policy.start=read(old/'first_input.json');policy.task=names[policy.start['instruction']];policy.params=gates[str(policy.task)]
                policy.raw=read(old/'raw_initial_state_guard.json')['canonical_float64_sha256']
                policy.physics=array_hash(np.load(old/'initial_sim_state.npy'))
                policy.trace=[json.loads(v) for v in (old/'action_trace.jsonl').read_text().splitlines()]
                previous=np.load(old/'actions.npy')
                for arm in ARMS:
                    folder=out/arm/cid;folder.mkdir(parents=True)
                    policy.dest,policy.arm=folder,arm
                    result=run_trial(policy,proc,parent,c['spec'],folder)
                    assert result['status']=='completed' and result['success'] is not None
                    actual=np.load(folder/'actions.npy')
                    prefix=len(actual) if policy.first_change is None else policy.first_change
                    np.testing.assert_array_equal(actual[:prefix],previous[:prefix])
                    if policy.first_change is None:assert len(actual)==len(previous) and int(result['success'])==int(ref['success'])
                    trace=[json.loads(v) for v in (folder/'action_trace.jsonl').read_text().splitlines()]
                    for j,item in enumerate(policy.events):
                        step=item['step'];n=min(8,len(actual)-step)
                        assert step==policy.gate.trigger+8*j and j==item['block'] and n>0
                        assert trace[step//8]['action_sha256']==item['command_sha256']
                        a=np.array(item['emitted'])[:n].copy();a[:,6]=np.where(a[:,6]<.5,1,-1)
                        np.testing.assert_array_equal(actual[step:step+n],a)
                    row=dict(case=cid,arm=arm,category=category,task=c['task_index'],success=int(result['success']),native_success=int(ref['success']),
                             steps=len(actual),end=result['termination_reason'],prefix=prefix,first_change=policy.first_change,events=policy.events,
                             actions=sha(folder/'actions.npy'),initial=sha(folder/'initial_sim_state.npy'),metadata=sha(folder/'metadata.json'),reference=ref['metadata_sha256'])
                    (folder/'verified.json').write_text(json.dumps(row));rows.append(row)
                    print('verified rollout',arm,cid,flush=True)
            ext.verify()
        finally:
            if proc.is_alive():parent.send(('stop',))
            parent.close();proc.join(timeout=12)
            if proc.is_alive():proc.terminate();proc.join()
    assert len(rows)==30
    (out/'completed.json').write_text(json.dumps(dict(rows=rows,job=allocation['JobId'],weights=sha(weightsfile),lock=sha(HERE/'development_lock.json'))))
if __name__=='__main__':main(sys.argv[1])
