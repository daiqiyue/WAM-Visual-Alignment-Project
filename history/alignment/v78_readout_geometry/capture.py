"""Capture only four clean windows' actual normalized readout inputs; no updates."""
import json
import os
import random
import statistics
import traceback

import numpy as np
import torch
from v33.common import ROOT, SHARED, digest, now, sha, write
from v34 import safe_storage
from v34.verify_training import same_values
from v6.checkpoint import rng
from v6.data import Windows
from v6.readout import tensor_digest
from v67_arps.utils import fingerprint, snapshot
from v72_native_anchor.core import Runtime, labels, field_loss
from v72_native_anchor.qualify import native_parity
from v76_bridge_fit_h200.probe import allocation

BASE = ROOT/'alignment/v78_readout_geometry'
ASSETS = SHARED/'assets/cosmos_visual_alignment/v78_readout_geometry'


@torch.no_grad()
def main():
    resources = allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = json.loads((BASE/'plan.json').read_text())
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k!='identity_sha256'})
    for f, expected in p['sources'].items():
        assert sha(ROOT/f) == expected, f
    assert sha(p['reference_fit']) == p['reference_fit_sha256']
    safe_storage.BASE = BASE
    capacity = safe_storage.storage_check(100_000_000)
    out = ASSETS/'attempt0'
    assert not out.exists(), 'No automatic retry or overwrite.'
    out.mkdir(parents=True)
    snapshot(out,p)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    runtime = Runtime(out/'runtime','future')
    initial = fingerprint(runtime.model)
    assert initial == p['common_initial_trainables_sha256']
    anchor = tensor_digest(runtime.model.anchor_readout)
    runtime.model.eval()
    assert not runtime.model.anchor_readout.norm.elementwise_affine
    assert tuple(runtime.model.anchor_readout.linear.weight.shape) == (1024,2048)
    train = Windows('train')
    parity = native_parity(runtime,train.get(p['train_indices'][0]))
    reference = json.loads(open(p['reference_fit']).read())
    saved_z, saved_prediction, saved_targets, rows, target_metadata = [],[],[],[],[]
    observed = {}
    def capture_norm(module,args,output):
        assert output.dtype == torch.float32
        observed['normalized'] = output.detach().float().cpu().numpy().copy()
    hook = runtime.model.anchor_readout.norm.register_forward_hook(capture_norm)
    try:
        for window,index in enumerate(p['train_indices']):
            item = train.get(index)
            assert item['key'] == p['train_samples'][str(index)]
            before = rng()
            current,future,valid,meta = runtime.teacher.targets(item,train)
            assert same_values(before,rng())
            truth,eligible = labels(current,future,valid,'future')
            assert eligible.all() and tuple(truth.shape) == (1,2,2,64,1024)
            saved_targets.append(truth.float().cpu().numpy())
            target_metadata.append(meta)
            for noise in p['noise_seeds']:
                features,_ = runtime.action_conditioning_pass(item['current'],noise+index)
                memories = runtime.memories(features,item['current'])
                assert len(memories) == 8 and all(torch.equal(v,features[17]) for v in memories)
                observed.clear()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred = runtime.model.anchor_readout(memories[0])
                    auxiliary = field_loss(pred,truth,eligible)
                z = observed['normalized']
                assert tuple(z.shape) == (1,2,2,64,2048)
                assert tuple(pred.shape) == tuple(truth.shape) and pred.dtype == torch.bfloat16
                native_aux = float(auxiliary)
                old = next(r for r in reference['samples'] if r['index']==index and r['noise_seed']==noise+index)
                assert old['sample']==item['key'] and native_aux == old['representation_loss'], (
                    'C0 readout capture differs from completed paired fit baseline',index,noise,native_aux,old['representation_loss'])
                saved_z.append(z)
                saved_prediction.append(pred.float().cpu().numpy())
                rows.append(dict(window=window,index=index,sample=item['key'],noise_seed=noise+index,
                                 native_auxiliary_loss=native_aux,reference_exact=True))
                del features,memories,pred
            write(BASE/'status.json',dict(status='running_capture',GPU_job=resources['job'],
                completed_windows=window+1,completed_noise_observations=len(rows),new_training_updates=0))
    finally:
        hook.remove()
    assert fingerprint(runtime.model)==initial and tensor_digest(runtime.model.anchor_readout)==anchor
    assert statistics.mean(r['native_auxiliary_loss'] for r in rows)==reference['mean_representation_loss']
    z = np.concatenate(saved_z,axis=0)
    pred = np.concatenate(saved_prediction,axis=0)
    truth = np.concatenate(saved_targets,axis=0)
    assert z.shape==(16,2,2,64,2048) and pred.shape==(16,2,2,64,1024) and truth.shape==(4,2,2,64,1024)
    assert max(np.abs(z.mean(axis=-1)).flat)<1e-4
    assert np.max(np.abs((z.astype(np.float64)**2).sum(-1)-2048))<.05
    safe_storage.storage_check(100_000_000)
    np.savez_compressed(out/'fields.npz',normalized_inputs=z,native_BF16_predictions=pred,
        teacher_targets=truth,window_for_observation=np.array([r['window'] for r in rows],dtype=np.int64))
    result=dict(status='completed',utc=now(),plan_sha256=p['identity_sha256'],resources=resources,
        data_file=str(out/'fields.npz'),data_sha256=sha(out/'fields.npz'),rows=rows,
        teacher_metadata=target_metadata,native_C0_parity=parity,
        common_initial_trainables_sha256=initial,model_weights_unchanged=True,readout_unchanged=True,
        norm_eps=runtime.model.anchor_readout.norm.eps,norm_affine=False,
        readout_weight_shape=[1024,2048],readout_sha256=p['readout_sha256'],
        all8actual_action_memories_equal_H17=True,
        native_auxiliary_mean=statistics.mean(r['native_auxiliary_loss'] for r in rows),
        reference_exact_all16=True,unique_training_windows=4,noise_observations=16,
        new_training_updates=0,new_rollouts=0,precision_gain_and_policy_unchanged=True,
        teacher_cost=runtime.teacher.cost(),capacity_before_write=capacity)
    write(out/'GPU_completed.json',result)
    write(BASE/'GPU_completed.json',dict(status='completed',result=str(out/'GPU_completed.json'),
                                        sha256=sha(out/'GPU_completed.json')))
    write(BASE/'status.json',dict(status='GPU_capture_completed_CPU_pending',GPU_job=resources['job'],new_training_updates=0))


if __name__=='__main__':
    try:
        main()
    except Exception:
        write(BASE/'failed.json',dict(status='failed',utc=now(),GPU_job=os.environ.get('SLURM_JOB_ID'),
                                    traceback=traceback.format_exc()))
        raise
