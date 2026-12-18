"""Add diagnostics before the ORIGINAL unchanged canonical-input assertion."""
import hashlib
import json
from pathlib import Path
import shutil
import argparse

import numpy as np
import torch

from v33.common import ROOT,write,now
from v34.evaluate_repair import Policy as OriginalPolicy
import v80_native7500_evaluation.evaluate as evaluator
from v6.checkpoint import rng,restore_rng

BASE=Path(__file__).resolve().parent

class CaptureBeforeGuard(OriginalPolicy):
    def action(self,current,seed):
        if self.calls==0 and self.dest is not None and not getattr(self,'ipc_preflight_active',False):
            ah=lambda x:hashlib.sha256(np.asarray(x).tobytes()).hexdigest()
            state=np.load(self.dest/'initial_sim_state.npy',allow_pickle=False)
            actual=dict(image_sha256=ah(current.image),wrist_sha256=ah(current.wrist_image),proprio_sha256=ah(current.proprio),instruction=current.instruction,post_warmup_simulator_state_sha256=ah(state))
            plan=json.loads((evaluator.BASE/'evaluation_plan.json').read_text());case=next(c for c in plan['cases'] if c['case_id']==self.case_id)
            expected=json.loads(Path(case['canonical_start_reference']).read_text())
            np.savez_compressed(self.dest/'first_current_before_guard.npz',image=np.asarray(current.image).copy(),wrist_image=np.asarray(current.wrist_image).copy(),proprio=np.asarray(current.proprio).copy(),instruction=np.array(current.instruction))
            write(self.dest/'first_current_before_guard.json',dict(utc=now(),actual=actual,expected=expected,field_exact={k:actual[k]==expected[k] for k in expected},original_guard_not_bypassed=True,observer_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
        return super().action(current,seed)

def main():
    # Original sampler, seeds, action execution, restore, cases and exact guards
    # remain in the frozen evaluator. The diagnostic only copies current arrays.
    parser=argparse.ArgumentParser();parser.add_argument('--arm',required=True);parser.add_argument('--shard',type=int,required=True)
    args,_=parser.parse_known_args()
    target=evaluator.BASE/'evaluation'/args.arm/f'shard{args.shard}'/'recovery_wrapper'
    target.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(__file__,target/'evaluate_capture.py')
    shutil.copyfile(BASE/'recovery_plan.json',target/'recovery_plan.json')
    evaluator.Policy=CaptureBeforeGuard
    original_restore=evaluator.restore
    def checked_restore(*arguments,**kwargs):
        runtime,contract=original_restore(*arguments,**kwargs)
        assets=Path('/path/to/shared/assets/cosmos_visual_alignment')
        fixture=assets/'v68_interface_audit/initial_observations/clean_t00_i07.npz'
        values=np.load(fixture,allow_pickle=False)
        from wrappers.models import CurrentObservation
        current=CurrentObservation(values['image'].copy(),values['wrist_image'].copy(),values['proprio'].copy(),str(values['instruction'].item()))
        values.close()
        state=np.load(assets/'v80_native7500_evaluation/rollouts/none/clean/clean_t00_i07/initial_sim_state.npy',allow_pickle=False)
        previous=rng()
        try:
            outputs=[]
            for name,cls in [('original',OriginalPolicy),('capture',CaptureBeforeGuard)]:
                dest=target/('parity_'+name);dest.mkdir(parents=True,exist_ok=True);np.save(dest/'initial_sim_state.npy',state)
                policy=cls(runtime,args.arm);policy.dest=dest;policy.case_id='clean_t00_i07';policy.reset()
                outputs.append(policy.action(current,7));assert policy.calls==1
            assert np.array_equal(outputs[0],outputs[1]),'Observation diagnostics changed physical actions'
            write(target/'GPU_capture_passthrough.json',dict(status='completed',physical_actions_bitwise_exact=True,
                checkpoint_sha256=contract['checkpoint_sha256'],shape=list(outputs[0].shape),action_predictions=2,
                executed_policy_actions=0,new_rollouts=0,new_training_updates=0,fixture=str(fixture)))
        finally:
            runtime.reference_cache.clear();restore_rng(previous)
        return runtime,contract
    evaluator.restore=checked_restore
    evaluator.main()

if __name__=='__main__':main()
