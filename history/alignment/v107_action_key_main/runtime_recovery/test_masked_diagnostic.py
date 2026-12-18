"""CPU-only real-update reproducer with a small synthetic parameter tensor."""
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import numpy as np
import torch
from v33.common import ROOT,write,sha,now
from v6.checkpoint import rng,restore_rng
from v6.data import Windows
from v34.verify_training import same_values
from v98_native_relation_qualification.runtime import update as original_update,optimizer
from v104_action_key_runtime.objective import key_relation_loss
from .masked_diagnostic import update as guarded_update,eligible_near_target

BASE=Path(__file__).parent/'masked_diagnostic_review'


class Data:
    split='train'
    episodes=[dict(episode_index=158,length=211)]
    def __init__(self,valid):self.valid=valid
    def spec(self,index):return dict(episode_index=158,frame=19 if self.valid else 208,split='train')
    def get(self,index):
        frame=self.spec(index)['frame']
        return dict(current=None,actions=None,action_mask=None,future_rgb=None,
            future_valid=np.array([frame+x<211 for x in [2,4,6,8]]),key='CPU_fixture')


class Runtime:
    def __init__(self,valid,arm='future'):
        generator=torch.Generator().manual_seed(112)
        self.model=torch.nn.Module();self.model.register_parameter('memory',torch.nn.Parameter(torch.randn(1,784,12,generator=generator)*.1))
        self.arm=arm;self.e=NS(transformer=self.model)
        self.target=(torch.randn(1,2,64,16,generator=generator),torch.randn(1,2,64,16,generator=generator),torch.tensor([valid]),{})
        self.teacher=NS(targets=lambda item,data:self.target) if arm!='none' else None
    def train_mode(self):self.model.train()
    def action_conditioning_pass(self,current,seed):return {17:self.model.memory},dict(GT_future_in_condition=False)
    def memories(self,features,current):return features[17]
    def action_loss(self,memories,item):return memories.square().mean()
    def auxiliary(self,features,targets):
        if self.arm=='none':return features[17].sum()*0
        current,future,valid,_=targets
        return key_relation_loss({i:features[17]*(1+i*.01) for i in range(8)},current,future,valid,self.arm)
    def video_training_pass(self,current,future,seed):return self.model.memory.square().mean()*.01


def state(rt,opt):
    return dict(parameters=copy.deepcopy(rt.model.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),rng=rng())


class Contracts(unittest.TestCase):
    def test_actual_planned_15000_mask_is_ineligible(self):
        data=Windows('train');valid,spec=eligible_near_target(data,14999)
        self.assertFalse(valid)
        self.assertEqual(spec,dict(episode_index=158,frame=208,episode_length=211))

    def test_original_real_update_false_diagnostic_assertion_before_step(self):
        for arm in ['current','future']:
            rt=Runtime(False,arm);opt=optimizer(rt);before=copy.deepcopy(rt.model.state_dict())
            with self.assertRaises(AssertionError):original_update(rt,Data(False),14999,opt,.0028814234069235284,diagnostic=True)
            self.assertTrue(same_values(before,rt.model.state_dict()));self.assertFalse(opt.state)

    def test_masked_guard_exactly_matches_original_update_without_diagnostic(self):
        for arm in ['current','future']:
            a=Runtime(False,arm);b=Runtime(False,arm);oa,ob=optimizer(a),optimizer(b);saved=rng()
            reference=original_update(a,Data(False),14999,oa,.0028814234069235284,diagnostic=False);expected=state(a,oa)
            restore_rng(saved);actual=guarded_update(b,Data(False),14999,ob,.0028814234069235284,diagnostic=True)
            self.assertIn('diagnostic_exemption',actual);actual.pop('diagnostic_exemption')
            self.assertEqual(reference,actual);self.assertTrue(same_values(expected,state(b,ob)))
            self.assertEqual(actual['auxiliary_KL'],0.);self.assertIsNone(actual['video_loss'])

    def test_valid_target_path_is_bit_exact_and_still_checks_gradients(self):
        a=Runtime(True);b=Runtime(True);oa,ob=optimizer(a),optimizer(b);saved=rng()
        reference=original_update(a,Data(True),16,oa,.0028814234069235284,diagnostic=True);expected=state(a,oa)
        restore_rng(saved);actual=guarded_update(b,Data(True),16,ob,.0028814234069235284,diagnostic=True)
        self.assertEqual(reference,actual);self.assertTrue(same_values(expected,state(b,ob)))
        self.assertGreater(actual['diagnostics']['auxiliary_to_video_LoRA'],0)


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_available()
    torch.set_num_threads(2);BASE.mkdir(parents=True,exist_ok=True)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    write(BASE/'CPU_result.json',dict(status='passed_real_update_masked_diagnostic_CPU_reproducer' if result.wasSuccessful() else 'failed_CPU_reproducer',
        utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        policy_GPU_updates=0,new_rollouts=0,synthetic_CPU_optimizer_only=True,full_C0_GPU_repair='not yet run',
        sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),Path(__file__).parent/'masked_diagnostic.py',ROOT/'alignment/v98_native_relation_qualification/runtime.py']}))
    assert result.wasSuccessful()


if __name__=='__main__':main()
