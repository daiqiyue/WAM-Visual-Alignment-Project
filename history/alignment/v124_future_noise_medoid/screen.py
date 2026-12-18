"""Check whether same-observation video-noise consensus preserves clean actions."""

from argparse import ArgumentParser
import hashlib
import os
from pathlib import Path
import random
from statistics import median
import time

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v92_checkpoint_io.checkpoint import load
from v94_parallel_predictive_evaluation.result_audit.audit import read
from v98_native_relation_qualification.runtime import Runtime
from v100_native_relation_evaluation.inference import pinned_model
from v121_adapter_interpolation.evaluation import BASE as V121, MANIFEST as PRIOR_MANIFEST
from v121_adapter_interpolation.evaluate_gpu import fixture_current

from .consensus import DRAW_OFFSETS, choose, normalized_actions, self_test


BASE = Path(__file__).resolve().parent
PLAN = BASE/'plan.json'


class DrawRuntime(Runtime):
    """Vary future video noise while the inherited actor uses its original seed."""

    video_offset = 0

    def action_conditioning_pass(self,current,seed,layers=None):
        return super().action_conditioning_pass(current,seed+self.video_offset,layers)

    def draws(self,current,seed):
        blocks,timing = [],[]
        assert self.video_offset == 0
        try:
            for offset in DRAW_OFFSETS:
                self.video_offset = offset
                torch.cuda.synchronize()
                start=time.monotonic()
                blocks.append(super().predict_action(current,seed))
                torch.cuda.synchronize()
                timing.append(time.monotonic()-start)
        finally:
            self.video_offset=0
        return np.stack(blocks),timing


def freeze():
    assert not PLAN.exists()
    tests=self_test()
    _,model=pinned_model('none')
    original=read(PRIOR_MANIFEST)
    prior=V121/'plan.json'
    locked=read(prior)
    assert len(locked['indices'])==142 and original['historical_native_sha256']==model['sha256']
    sources=[BASE/'consensus.py',BASE/'screen.py',BASE/'SCREEN_GPU.sbatch',PRIOR_MANIFEST,prior,
             ROOT/'alignment/v6/runtime.py',ROOT/'alignment/src/runtime.py']
    p=dict(utc=now(),checkpoint_sha256=model['sha256'],step=5000,clean_train_only_checkpoint=True,
           validation_indices=locked['indices'],validation_manifest_sha256=sha(prior),draw_offsets=list(DRAW_OFFSETS),
           clean_replay_fixtures={k:v for k,v in original['fixtures'].items() if k.startswith('clean_')},
           sources={str(f):sha(f) for f in sources},tests=tests,
           policy='Original action diffusion seed, three fixed video draws, intact normalized L1 medoid chunk',
           selection='Proceed to fixed closed-loop only if both full-chunk and first-four clean continuous MAE are <=1.05x original',
           allowance=1.05,Plus_images_or_outcomes_for_selection=False)
    p['identity_sha256']=digest(p)
    write(PLAN,p)
    return p


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(path)==expected for path,expected in p['sources'].items())
    assert p['draw_offsets']==list(DRAW_OFFSETS) and p['tests']==self_test()
    return p


def restore(out,p):
    q,m=pinned_model('none')
    assert m['step']==p['step'] and m['sha256']==p['checkpoint_sha256']
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    rt=DrawRuntime(out,'none',0,inference=True)
    record=load(m['receipt'],rt,q,opt=None)
    state=dict(rt.model.named_parameters())
    assert len(record['parameters'])==336 and rt.teacher is None
    assert all(torch.equal(state[k].detach().cpu(),v) for k,v in record['parameters'].items())
    return rt


def action_sha(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def replay(rt,fixtures):
    rows=[]
    for name,c in fixtures.items():
        obs=fixture_current(c)
        cpu_rng,gpu_rng=torch.get_rng_state(),torch.cuda.get_rng_state()
        baseline=rt.predict_action(obs,c['video_seed'])
        motions,_=rt.draws(obs,c['video_seed'])
        ids=[action_sha(a) for a in motions]
        verify=rt.predict_action(obs,c['video_seed'])
        assert ids[0]==c['expected_action_sha256'] and np.array_equal(motions[0],baseline)
        assert torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(gpu_rng,torch.cuda.get_rng_state())
        assert np.array_equal(verify,baseline) and rt.model.action_model.routing_trace==list(range(8))*4
        assert rt.model.action_model._memories is None
        pick,chunk,_=choose(motions,rt.adapter.stats)
        assert action_sha(chunk)==ids[pick]
        rows.append(dict(case=name,anchor_hash_verified=True,saved_candidate_hashes=ids,chosen=pick,global_RNG_unchanged=True))
    assert len(rows)==2
    return rows


def losses(action, target, mask):
    error=np.abs(action[:,:6]-target[:,:6])
    valid=mask[:,:6].astype(bool)
    assert valid[:4].any()
    return float(error[valid].mean()),float(error[:4][valid[:4]].mean())


def run():
    dev=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    p=checked()
    job=os.environ['SLURM_JOB_ID']
    out=BASE/f'GPU_{job}'
    out.mkdir()
    rt=restore(out/'runtime',p)
    fingerprint_before=fingerprint(rt.model)
    tracked={name:t.detach().cpu().clone() for name,t in rt.model.named_parameters() if t.requires_grad}
    assert len(tracked)==336
    fixture=replay(rt,p['clean_replay_fixtures'])
    rt.model.eval().requires_grad_(False)
    val=Windows('validation')
    rows=[]
    for index in p['validation_indices']:
        item=val.get(index)
        assert item['split']=='validation'
        motions,timing=rt.draws(item['current'],900+index)
        selected,chunk,distances=choose(motions,rt.adapter.stats)
        assert np.array_equal(chunk,motions[selected])
        a,b=losses(normalized_actions(motions[0],rt.adapter.stats),item['actions'],item['action_mask'])
        c,d=losses(normalized_actions(chunk,rt.adapter.stats),item['actions'],item['action_mask'])
        rows.append(dict(index=index,sample=item['key'],episode_index=item['episode_index'],selected=selected,
                         original_full_MAE=a,original_first_four_MAE=b,consensus_full_MAE=c,
                         consensus_first_four_MAE=d,full_chunk_changed=not np.array_equal(motions[0],chunk),
                         gripper_changed=not np.array_equal(motions[0,:,6],chunk[:,6]),
                         medoid_costs=distances.tolist(),timing_seconds=timing))
        if len(rows)%10==0:
            write(out/'progress.json',dict(utc=now(),rows=rows,fixture=fixture,new_scored_rollouts=0))
    assert len(rows)==142 and len({r['episode_index'] for r in rows})==71
    assert rt.teacher is None and not any(t.requires_grad for t in rt.model.parameters())
    current=dict(rt.model.named_parameters())
    assert all(torch.equal(v,current[k].detach().cpu()) for k,v in tracked.items())
    fields=('original_full_MAE','original_first_four_MAE','consensus_full_MAE','consensus_first_four_MAE')
    metrics={f:sum(r[f] for r in rows)/len(rows) for f in fields}
    passed=(metrics['consensus_full_MAE']<=p['allowance']*metrics['original_full_MAE'] and
            metrics['consensus_first_four_MAE']<=p['allowance']*metrics['original_first_four_MAE'])
    write(out/'completed.json',dict(utc=now(),GPU_job=job,node=dev['NodeList'],plan_sha256=p['identity_sha256'],
          status='completed_clean_only_consensus_screen',initial_fingerprint=fingerprint_before,parameter_sha_unchanged=True,
          fixture=fixture,metrics=metrics,clean_eligible=passed,rows=rows,
          changed_chunks=sum(r['full_chunk_changed'] for r in rows),changed_gripper_chunks=sum(r['gripper_changed'] for r in rows),
          original_single_draw_median_seconds=median(r['timing_seconds'][0] for r in rows),
          consensus_three_draws_median_seconds=median(sum(r['timing_seconds']) for r in rows),
          new_optimizer_updates=0,new_scored_rollouts=0))
    print(metrics,passed,flush=True)


if __name__=='__main__':
    a=ArgumentParser()
    a.add_argument('--freeze',action='store_true')
    freeze() if a.parse_args().freeze else run()
