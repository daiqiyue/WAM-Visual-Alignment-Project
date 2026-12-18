"""Execute a fixed donor policy between observed pregrasp and a causal release."""
import json
import multiprocessing as mp
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from .detector import HERE,W,features,probability
from research_week_20261204.joint_action_selection.deploy import (Policy,run_trial,CurrentObservation,array_hash,
    checked_renderer,CONTRACT,numerical_renderer,live_allocation,read,sha,ALIGN,OnlineGate)
from v398_texture_rank_routing import development as route

ARMS=('fixed24','observed','until_end')
CATEGORIES=('Clean','Light Conditions','Background Textures','Sensor Noise')


class SwitchPolicy(Policy):
    def __init__(self,rt,pair,detector):
        super().__init__(rt)
        self.pair=pair
        self.detector=detector

    def reset(self):
        assert self.pair.mode=='anchor'
        self.gate=OnlineGate(self.params)
        self.poses=[];self.declared=None;self.events=[]
        return super().reset()

    def action(self,current,seed):
        k=self.calls;step=8*k
        if k==0:
            inputs=dict(zip(('image_sha256','wrist_sha256','proprio_sha256'),map(array_hash,(current.image,current.wrist_image,current.proprio))),instruction=current.instruction)
            assert inputs==self.start
            assert array_hash(np.load(self.dest/'initial_sim_state.npy'))==self.physics
            assert read(self.dest/'raw_initial_state_guard.json')['canonical_float64_sha256']==self.raw
        self.poses.append(current.proprio.copy())
        self.gate.advance(current.proprio)
        trigger=self.gate.trigger
        score=probability(self.detector,features(self.poses))
        if trigger is not None and self.declared is None and score>=self.detector['settings']['observed']:
            self.declared=step
        donor=trigger is not None and (self.arm=='until_end' or (self.arm=='fixed24' and step<trigger+24)
                                       or (self.arm=='observed' and self.declared is None))
        mode='donor' if donor else 'anchor'
        predict=self.runtime.predict_action
        def routed(obs,key):
            assert key==seed+k
            value,actual=route.execute(self.runtime,self.pair,obs,key,mode,predict)
            assert actual==key
            return value
        with patch.object(self.runtime,'predict_action',routed):
            emitted=super().action(current,seed)
        self.events.append(dict(step=step,mode=mode,score=score,onset=trigger,declared=self.declared,action=array_hash(emitted)))
        return emitted


@torch.no_grad()
def main(which):
    cat=CATEGORIES[which]
    alloc=live_allocation(); lock=read(HERE/'direct_lock.json')
    assert all(sha(k)==v for k,v in lock['sources'].items())
    plan=route.mix.checked()
    source=read(W/'motion_direct/lock.json')
    cases=[r for r in source['cases'] if r['category']==cat]
    assert len(cases)==10 and source['checkpoint_sha256']==plan['native']['receipt']['sha256']
    assert checked_renderer(CONTRACT)['identity_sha256']==read(ALIGN/'v184_query_free_wrist_policy/development/plan.json')['renderer']
    hist={r['case_id']:r for r in read(ALIGN/'v184_query_free_wrist_policy/development/summary.json')['rows'] if r['arm']=='query_free_wrist_alignment'}
    out=HERE/('direct_'+alloc['JobId']);out.mkdir()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    gates=read(W/'causal_approach/stage_7551412/parameters.json')
    names=read(W/'motion_direct/clean_motion_weights.json')['instruction_map']
    results=[]
    with TemporaryDirectory() as tmp:
        rt=route.mix.native.restored(Path(tmp),dict(checkpoint=source['checkpoint_sha256']),plan['native'],plan)
        pair=route.mix.PairedMemory(rt,plan)
        for mode,fixture in plan['fixture'].items():
            assert sha(fixture['obs'])==fixture['obs_sha256'] and sha(fixture['actions'])==fixture['action_sha256']
            with np.load(fixture['obs']) as f:obs=CurrentObservation(f['image'],f['wrist_image'],f['proprio'],str(f['instruction'].item()))
            expected=np.load(fixture['actions'])[:8].copy();expected[:,6]=expected[:,6]<0
            actual,_=route.execute(rt,pair,obs,fixture['seed'],mode,rt.predict_action)
            np.testing.assert_array_equal(actual,expected)
        policy=SwitchPolicy(rt,pair,read(HERE/'detector.json'))
        ctx=mp.get_context('spawn');parent,child=ctx.Pipe()
        proc=ctx.Process(target=numerical_renderer,args=(child,cases[0]['suite'],str(out),rt.mode))
        proc.start();child.close()
        try:
            for c in cases:
                cid=c['case_id'];ref=hist[cid];old=Path(ref['metadata']).parent
                assert ref['policy_seed']==7 and sha(old/'metadata.json')==ref['metadata_sha256'] and sha(old/'actions.npy')==ref['executed_action_array_sha256']
                policy.start=read(old/'first_input.json');policy.params=gates[str(names[policy.start['instruction']])]
                policy.raw=read(old/'raw_initial_state_guard.json')['canonical_float64_sha256']
                policy.physics=array_hash(np.load(old/'initial_sim_state.npy')); previous=np.load(old/'actions.npy')
                for arm in ARMS:
                    folder=out/arm/cid;folder.mkdir(parents=True)
                    policy.dest,policy.arm=folder,arm
                    result=run_trial(policy,proc,parent,c['spec'],folder)
                    assert result['status']=='completed' and result['success'] is not None
                    actual=np.load(folder/'actions.npy')
                    donned=[e['step'] for e in policy.events if e['mode']=='donor']
                    prefix=donned[0] if donned else len(actual)
                    np.testing.assert_array_equal(actual[:prefix],previous[:prefix])
                    if not donned: assert len(actual)==len(previous) and int(ref['success'])==int(result['success'])
                    trace=[json.loads(v) for v in (folder/'action_trace.jsonl').read_text().splitlines()]
                    assert [e['action'] for e in policy.events]==[t['action_sha256'] for t in trace]
                    (folder/'decisions.json').write_text(json.dumps(policy.events))
                    row=dict(case=cid,arm=arm,category=cat,task=c['task_index'],success=int(result['success']),native=int(ref['success']),
                        steps=len(actual),end=result['termination_reason'],onset=policy.gate.trigger,declared=policy.declared,
                        donor_steps=sum(min(8,len(actual)-s) for s in donned),prefix=prefix,actions=sha(folder/'actions.npy'),
                        initial=sha(folder/'initial_sim_state.npy'),metadata=sha(folder/'metadata.json'),
                        decisions=sha(folder/'decisions.json'),reference=ref['metadata_sha256'])
                    (folder/'verified.json').write_text(json.dumps(row));results.append(row)
                    print('verified',cid,arm,flush=True)
            assert pair.mode=='anchor' and pair.fingerprint(rt.model)==plan['native']['fingerprint']
        finally:
            if proc.is_alive():parent.send(('stop',))
            parent.close();proc.join(timeout=12)
            if proc.is_alive():proc.terminate();proc.join()
    assert len(results)==30
    (out/'completed.json').write_text(json.dumps(dict(rows=results,job=alloc['JobId'],lock=sha(HERE/'direct_lock.json'))))
if __name__=='__main__':main(int(sys.argv[1]))
