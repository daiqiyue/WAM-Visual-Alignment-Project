"""Only the completed, CPU-verified, fixed5000 artifact may be deployed."""
import json
import random
from pathlib import Path

import numpy as np
import torch

from v33.common import ROOT,sha,write
from v6.data import Windows
from v90_parallel_predictive_policy.runtime import Runtime
from v92_checkpoint_io.checkpoint import load

MAIN=ROOT/'alignment/v93_parallel_predictive_main'
ARMS=('none','current','future')


def pinned_model(arm):
    assert arm in ARMS
    proof=json.loads((MAIN/'completed.json').read_text())
    assert proof['status']=='completed_all3_fixed5000_GPU_CPU_verified'
    p=json.loads((MAIN/'plan.json').read_text())
    assert proof['plan_sha256']==p['identity_sha256']
    for f,h in p['sources'].items():assert sha(ROOT/f)==h,f
    result=next(r for r in proof['results'] if r['arm']==arm)
    assert result['updates']==5000 and result['selected_evaluation_step']==5000
    point=next(r for r in result['checkpoints'] if r['step']==5000)
    receipt=point['receipt']
    assert receipt['exact_training_resume_available']
    assert receipt['format']=='gzip_of_original_torch_serialization'
    assert sha(receipt['path'])==receipt['sha256']
    return p,dict(arm=arm,step=5000,checkpoint=receipt['path'],sha256=receipt['sha256'],receipt=receipt)


def restore(out,arm):
    p,model=pinned_model(arm)
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    rt=Runtime(out,arm,0,inference=True)
    x=load(model['receipt'],rt,p,opt=None)
    assert x['step']==5000 and x['exact_training_resume_available']
    tensors=len(x['parameters']);del x
    assert rt.teacher is None and not hasattr(rt,'validation_teacher')
    rt.model.eval()
    current=Windows('validation').get(0)['current']
    before=rt.predict_action(current,7)
    assert hasattr(rt.model,'state_heads')
    del rt.model.state_heads
    rt.model.eval().requires_grad_(False)
    after=rt.predict_action(current,7)
    assert np.array_equal(before,after) and before.shape==(8,7) and np.isfinite(after).all()
    reader=rt.model.action_model.reader
    assert rt.model.action_model.routing_trace==list(range(8))*4
    assert all(r['native_memory_tokens']==784 and r['query_length']==9 and r['predicted_state_tokens']==32 for r in reader.trace)
    assert reader._states is None and rt.model.action_model.base._memories is None
    contract=dict(status='completed_real_deployment_restore',arm=arm,checkpoint_step=5000,
        checkpoint_sha256=model['sha256'],uncompressed_checkpoint_sha256=model['receipt']['uncompressed_sha256'],
        main_plan_sha256=p['identity_sha256'],restored_trainable_tensors=tensors,
        online_teacher=False,teacher_and_loss_heads_removed=True,original_BF16_sampler_and_normalization=True,
        loss_head_removal_physical_actions_exact=True,native784_and_parallel32_retained=True,
        actual9queries_original_action_position_indices=True,all8readers_4native_sampling_steps=True,
        only_current_RGB_wrist_proprio_instruction_in_input=True,
        predicted_horizons=[[2,4,6,8],[10,12,14,16]],teacher_or_true_future_in_action_input=False,
        new_rollouts=0,optimizer_updates=0)
    write(Path(out)/'inference_contract.json',contract)
    return rt,contract,model
