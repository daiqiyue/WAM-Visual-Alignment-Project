"""Execute joint selection against the original physical task and paired starts."""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from wrappers.models import CurrentObservation
from v3.evaluate import Policy, run_trial
from v33.evaluate import array_hash
from v125_plus_glass_replay.production_renderer import CONTRACT, checked as checked_renderer
from v499_authorized_ice_evaluation.dispatch import live_allocation
from research_week_20261204.causal_approach.gate import OnlineGate, read, sha
from research_week_20261204.local_grasp_likelihood.run import Extractor
from research_week_20261204.motion_direct.run import numerical_renderer
from .extract import HERE,ALIGN,proposals,appearance
from .fit import load_weights
from .model import ARMS,OFFSETS,inputs,pick

WEEK=HERE.parent

class JointPolicy(Policy):
    def __init__(self,ext,weights):
        super().__init__(ext.rt)
        self.ext=ext
        self.weights=weights

    def reset(self):
        self.gate=OnlineGate(self.params)
        self.events=[]
        self.first_change=None
        return super().reset()

    def action(self,current,seed):
        assert seed==7
        k=self.calls
        if k==0:
            imgs=(current.image,current.wrist_image,current.proprio)
            fields=('image_sha256','wrist_sha256','proprio_sha256')
            assert dict(zip(fields,map(array_hash,imgs)),instruction=current.instruction)==self.start
            assert array_hash(np.load(self.dest/'initial_sim_state.npy'))==self.physics
            assert read(self.dest/'raw_initial_state_guard.json')['canonical_float64_sha256']==self.raw
        probability,active=self.gate.advance(current.proprio)
        if not active:
            native=super().action(current,seed)
            if self.first_change is None:
                assert array_hash(native)==self.trace[k]['action_sha256']
            return native
        torch.cuda.synchronize();start=time.perf_counter()
        base=seed+k
        raw,draws=proposals(self.runtime,current,base)
        if self.first_change is None:
            assert array_hash(raw[0])==self.trace[k]['action_sha256']
        block=(8*k-self.gate.trigger)//8
        vis=None
        if self.arm!='state_only':
            images=[np.asarray(Image.fromarray(v).resize((128,128),Image.Resampling.BOX)) for v in (current.image,current.wrist_image)]
            vis=appearance(self.ext,CurrentObservation(*images,current.proprio,current.instruction))
        x=inputs(current.proprio,block,np.median(draws,axis=0),vis)
        choice,scores=pick(self.weights[self.task,self.arm],draws,x)
        emitted=raw[choice]
        if self.first_change is None and not np.array_equal(emitted,raw[0]):
            self.first_change=8*k
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        self.calls+=1;self.latencies.append(elapsed)
        self.events.append(dict(step=8*k,block=block,probability=probability,choice=choice,selected_action_seed=base+1+OFFSETS[choice],
            base_video_seed=base,base_action_seed=base+1,candidate_action_seeds=[base+1+i for i in OFFSETS],
            scores=scores.tolist(),native=raw[0].tolist(),emitted=emitted.tolist(),seconds=elapsed,
            candidate_hashes=[array_hash(v) for v in raw],command_sha256=array_hash(emitted)))
        return emitted


@torch.no_grad()
def main(category):
    allocation=live_allocation()
    lock=read(HERE/'lock.json')
    assert all(sha(k)==v for k,v in lock['sources'].items())
    receipt=read(HERE/'results/completed.json')
    weightsfile=HERE/'results/scorers.npz'
    assert receipt['complete'] and receipt['weights']==sha(weightsfile) and receipt['fixtures']==630
    assert receipt['qualified_by_identity'] and receipt['protocol']==sha(HERE/'protocol.md')
    assert checked_renderer(CONTRACT)['identity_sha256']==read(ALIGN/'v184_query_free_wrist_policy/development/plan.json')['renderer']
    source=read(WEEK/'motion_direct/lock.json');cases=[c for c in source['cases'] if c['category']==category]
    assert len(cases)==10
    hist={r['case_id']:r for r in read(ALIGN/'v184_query_free_wrist_policy/development/summary.json')['rows'] if r['arm']=='query_free_wrist_alignment'}
    out=HERE/('direct_'+allocation['JobId']);out.mkdir()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    gates=read(WEEK/'causal_approach/stage_7551412/parameters.json')
    names=read(WEEK/'motion_direct/clean_motion_weights.json')['instruction_map']
    rows=[]
    with TemporaryDirectory() as tmp:
        ext=Extractor(Path(tmp)/'runtime')
        policy=JointPolicy(ext,load_weights(weightsfile))
        ctx=mp.get_context('spawn');parent,child=ctx.Pipe()
        proc=ctx.Process(target=numerical_renderer,args=(child,cases[0]['suite'],str(out),ext.rt.mode))
        proc.start();child.close()
        try:
            for c in cases:
                cid=c['case_id'];ref=hist[cid];old=Path(ref['metadata']).parent
                assert ref['policy_seed']==7 and ref['checkpoint_sha256']==source['checkpoint_sha256']
                assert sha(old/'metadata.json')==ref['metadata_sha256'] and sha(old/'actions.npy')==ref['executed_action_array_sha256']
                policy.start=read(old/'first_input.json')
                policy.task=names[policy.start['instruction']];policy.params=gates[str(policy.task)]
                policy.raw=read(old/'raw_initial_state_guard.json')['canonical_float64_sha256']
                policy.physics=array_hash(np.load(old/'initial_sim_state.npy'))
                policy.trace=[json.loads(v) for v in (old/'action_trace.jsonl').read_text().splitlines()]
                historical=np.load(old/'actions.npy')
                for arm in ARMS:
                    dest=out/arm/cid;dest.mkdir(parents=True)
                    policy.dest,policy.arm=dest,arm
                    result=run_trial(policy,proc,parent,c['spec'],dest)
                    assert result['status']=='completed' and result['success'] is not None
                    acts=np.load(dest/'actions.npy')
                    prefix=len(acts) if policy.first_change is None else policy.first_change
                    np.testing.assert_array_equal(acts[:prefix],historical[:prefix])
                    if policy.first_change is None:
                        assert len(acts)==len(historical) and int(result['success'])==int(ref['success'])
                    trace=[json.loads(v) for v in (dest/'action_trace.jsonl').read_text().splitlines()]
                    for j,item in enumerate(policy.events):
                        step=item['step'];n=min(8,len(acts)-step)
                        assert step==policy.gate.trigger+8*j and j==item['block'] and n>0
                        assert trace[step//8]['action_sha256']==item['candidate_hashes'][item['choice']]==item['command_sha256']
                        executed=np.array(item['emitted'])[:n].copy()
                        executed[:,6]=np.where(executed[:,6]<.5,1,-1)
                        np.testing.assert_array_equal(acts[step:step+n],executed)
                    row=dict(case=cid,arm=arm,category=category,task=c['task_index'],success=int(result['success']),
                        native_success=int(ref['success']),steps=len(acts),end=result['termination_reason'],trigger=policy.gate.trigger,
                        first_change=policy.first_change,prefix=prefix,events=policy.events,actions=sha(dest/'actions.npy'),
                        metadata=sha(dest/'metadata.json'),reference=ref['metadata_sha256'])
                    (dest/'verified.json').write_text(json.dumps(row));rows.append(row)
                    print('Verified',cid,arm,len(acts),flush=True)
            ext.verify()
        finally:
            if proc.is_alive():parent.send(('stop',))
            parent.close();proc.join(timeout=12)
            if proc.is_alive():proc.terminate();proc.join()
    assert len(rows)==30
    (out/'completed.json').write_text(json.dumps(dict(rows=rows,job=allocation['JobId'],weights=sha(weightsfile),
                         lock=sha(HERE/'lock.json'),new_rollouts=30)))
if __name__=='__main__':main(sys.argv[1])
