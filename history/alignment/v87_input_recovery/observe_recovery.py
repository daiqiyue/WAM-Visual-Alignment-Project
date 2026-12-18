"""Observe full-renderer inputs before the unchanged canonical guard."""
import argparse,json,hashlib,os,shutil
from pathlib import Path
import numpy as np
import torch
from v33.common import ROOT,SHARED,write,sha,now
from v6.checkpoint import rng,restore_rng
from v34.evaluate_repair import Policy as OriginalPolicy
import v87_clean_control.evaluate as evaluator

BASE=ROOT/'alignment/v87_input_recovery'
ORIGINAL_PLAN=ROOT/'alignment/v87_clean_control/plan.json'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v87_input_recovery/recovered_control'


class ObserveBeforeGuard(OriginalPolicy):
    def action(self,current,seed):
        if self.calls==0 and self.dest is not None and not getattr(self,'ipc_preflight_active',False):
            ah=lambda x:hashlib.sha256(np.asarray(x).tobytes()).hexdigest()
            sim=np.load(self.dest/'initial_sim_state.npy',allow_pickle=False)
            actual=dict(image_sha256=ah(current.image),wrist_sha256=ah(current.wrist_image),proprio_sha256=ah(current.proprio),instruction=current.instruction,post_warmup_simulator_state_sha256=ah(sim))
            p=json.loads(ORIGINAL_PLAN.read_text());c=next(c for c in p['cases'] if c['case_id']==self.case_id)
            expected=json.loads(Path(c['canonical_start_reference']).read_text())
            np.savez_compressed(self.dest/'first_current_before_guard.npz',image=np.asarray(current.image).copy(),wrist_image=np.asarray(current.wrist_image).copy(),proprio=np.asarray(current.proprio).copy(),instruction=np.array(current.instruction))
            write(self.dest/'first_current_before_guard.json',dict(utc=now(),actual=actual,expected=expected,
                field_exact={k:actual[k]==expected[k] for k in expected},original_guard_unchanged=True,
                observer_source_sha256=sha(__file__)))
        return super().action(current,seed)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,choices=[0,1],required=True);args=parser.parse_args()
    p=json.loads((BASE/'recovery_plan.json').read_text())
    assert os.environ['SLURMD_NODENAME']==p['nodes'][str(args.shard)]
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    assert sha(ORIGINAL_PLAN)==p['original_plan_file_sha256']
    evaluator.BASE=BASE/'recovered_evaluation';evaluator.ASSETS=ASSETS;evaluator.Policy=ObserveBeforeGuard
    original_restore=evaluator.restore
    def restore_observed(out,scientific):
        rt,contract=original_restore(out,scientific)
        root=SHARED/'assets/cosmos_visual_alignment';fixture=root/'v68_interface_audit/initial_observations/clean_t00_i07.npz'
        values=np.load(fixture,allow_pickle=False)
        from wrappers.models import CurrentObservation
        current=CurrentObservation(values['image'].copy(),values['wrist_image'].copy(),values['proprio'].copy(),str(values['instruction'].item()));values.close()
        state=np.load(root/'v80_native7500_evaluation/rollouts/none/clean/clean_t00_i07/initial_sim_state.npy',allow_pickle=False)
        old=rng();outputs=[];target=ASSETS/'deployment'/os.environ['SLURM_JOB_ID'];target.mkdir(parents=True,exist_ok=True)
        try:
            for name,cls in [('original',OriginalPolicy),('observer',ObserveBeforeGuard)]:
                dest=target/name;dest.mkdir(exist_ok=False);np.save(dest/'initial_sim_state.npy',state)
                policy=cls(rt,scientific['model']['arm']);policy.dest=dest;policy.case_id='clean_t00_i07';policy.reset()
                outputs.append(policy.action(current,7));assert policy.calls==1
            assert np.array_equal(outputs[0],outputs[1])
            write(target/'observer_passthrough.json',dict(status='completed',physical_actions_bitwise_equal=True,
                 predictions=2,executed_policy_actions=0,new_rollouts=0,checkpoint_sha256=contract['checkpoint_sha256']))
        finally:rt.reference_cache.clear();restore_rng(old)
        return rt,contract
    evaluator.restore=restore_observed
    evaluator.main()

if __name__=='__main__':main()
