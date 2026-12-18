"""Matched policy updates with wrist track supervision detached or aligned."""

from argparse import ArgumentParser
import gc
import io
import os
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v34.verify_training import same_values
from v84_head_fit.checkpoint import cpu_copy, load as load_memory, payload
from v92_checkpoint_io.checkpoint import load
from v98_native_relation_qualification.qualify import state
from v98_native_relation_qualification.runtime import optimizer
from v100_native_relation_evaluation.inference import pinned_model
from v107_action_key_main.common import assert_training_allowed
from v110_key_selected_evaluation.dispatch_ood import observe
from v124_future_noise_medoid.consensus import normalized_actions
from v124_future_noise_medoid.screen import checked as native_plan, restore
from v129_motion_correspondence.qualify import actor

from .mine import BASE, GRID, OFFSETS, TARGETS
from .probe import average_precision, measure, read, target, wrist_tokens
from .production_targets import ARRAY, FIRST, LAST, RECEIPT


PLAN = BASE/'matched_qualification_plan.json'
DECISION = BASE/'matched_qualification_decision.json'
STEPS = 128
ARMS = ('readout_only', 'align_future_wrist')


class MotionHead(nn.Sequential):
    def __init__(self, width=2048):
        super().__init__(nn.Linear(2 * width, 128), nn.GELU(), nn.Linear(128, len(OFFSETS) * 3))

    def forward(self, hidden):
        current, future = wrist_tokens(hidden)
        width = (current.shape[-1],)
        input_features = torch.cat((F.layer_norm(current.detach(), width), F.layer_norm(future, width)), dim=-1)
        return super().forward(input_features).reshape(GRID**2, len(OFFSETS), 3).transpose(0, 1)


def losses(prediction, labels, valid, scale):
    displacement, logits = prediction[..., :2], prediction[..., 2]
    moving = (labels.norm(dim=-1) >= 2.) & valid
    quiet = valid & ~moving
    count = valid.sum(dim=1)
    if not bool(count.any()):
        return None
    error = F.smooth_l1_loss(displacement, labels / scale[:, None, :], reduction='none').mean(dim=-1)
    appearance = []
    for j in range(len(OFFSETS)):
        if not bool(count[j]):
            continue
        local = [F.softplus(-logits[j, moving[j]]), F.softplus(logits[j, quiet[j]])]
        classification = torch.stack([term.mean() for term in local if term.numel()]).mean()
        regression = error[j, moving[j]].mean() if bool(moving[j].any()) else error[j, valid[j]].mean()
        appearance.append(classification + .25 * regression)
    return torch.stack(appearance).mean()


def tests():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(136)
        hidden = torch.randn(1, 784, 8).requires_grad_()
        head = MotionHead(8)
        pred = head(hidden)
        labels = torch.zeros((len(OFFSETS), GRID**2, 2)); labels[0, 0, 0] = 3
        valid = torch.zeros_like(labels[..., 0], dtype=torch.bool); valid[0, :2] = True
        scale = torch.ones(len(OFFSETS), 2)
        loss = losses(pred, labels, valid, scale)
        d, = torch.autograd.grad(loss, hidden, retain_graph=True)
        parts = d.reshape(2,14,28,8)
        assert not parts[0].any() and not parts[1,:,:14].any() and parts[1,:,14:].any()
        separate, = torch.autograd.grad(loss, pred)
        assert not separate[1].any() and not separate[0,2:].any()
        assert losses(pred, labels, torch.zeros_like(valid), scale) is None
    return dict(only_future_wrist_direct_gradient=True, missing_cells_no_gradient=True,
                absent_horizon_no_gradient=True, missing_window_no_auxiliary=True)


def freeze():
    assert not PLAN.exists() and not DECISION.exists()
    job = read(BASE/'recovery_7193979.json')['GPU_job']
    assert observe(job) == ('COMPLETED', '0:0')
    raw = BASE/f'GPU_{job}/completed.json'
    receipt = read(raw)
    assert receipt['status'] == 'completed_clean_track_readout' and receipt['trainable_weights_unchanged']
    assert receipt['new_updates'] == receipt['new_rollouts'] == 0 and receipt['no_Plus_access']
    assert receipt['clean_training_windows'] == 924 and receipt['clean_validation_windows'] == 142
    initial_probe = read(BASE/'probe_plan.json')
    assert receipt['plan_sha256'] == initial_probe['identity_sha256']
    learned = {}
    for offset in OFFSETS:
        m = receipt['results'][str(offset)]['metrics']
        future, baseline = (m[k] for k in ('wrist_current_and_future', 'pose_task_grid'))
        learned[offset] = dict(wrist_current_future_AP=future['moving_average_precision'], pose_task_AP=baseline['moving_average_precision'],
                               wrist_current_future_active_EPE=future['moving_vector_endpoint_error_px'],
                               pose_task_active_EPE=baseline['moving_vector_endpoint_error_px'])
    # Ask whether either horizon brings a nonvisual-residual signal. Keep both
    # horizons and the same objective for both qualification arms.
    eligible = any(row['wrist_current_future_AP'] > row['pose_task_AP'] or
                   row['wrist_current_future_active_EPE'] < row['pose_task_active_EPE'] for row in learned.values())
    decision = dict(utc=now(), frozen_probe_sha256=sha(raw), metrics=learned, eligible=eligible,
                    test=tests(), rule='visual wrist readout vs pose-task-grid on motion AP or active-pixel EPE in at least one fixed horizon')
    write(DECISION, decision)
    if not eligible:
        return
    data = read(RECEIPT)
    assert observe(data['job']) == ('COMPLETED', '0:0') and data['clean_train_only'] and data['Plus_frames'] == 0
    assert (data['start'], data['end_exclusive'], data['array_sha256']) == (FIRST, LAST, sha(ARRAY))
    _, native = pinned_model('none')
    assert native['step'] == FIRST and native['sha256'] == initial_probe['native']
    input_files = (Path(__file__), BASE/'MATCHED_GPU.sbatch', BASE/'probe_plan.json', ARRAY, RECEIPT, TARGETS, raw,
                   ROOT/'alignment/v129_motion_correspondence/qualify.py', ROOT/'dataset_split_v3.json')
    p = dict(utc=now(), native=native['sha256'], split='clean LIBERO-10 only', train=list(range(FIRST,FIRST+STEPS)),
             calibration=list(range(FIRST+220,FIRST+280)), validation_windows=142, weight_fraction=.15,
             arms=list(ARMS), images_in_policy='only current original RGB and sampled future latents',
             eligibility_sha256=sha(DECISION), sources={str(path):sha(path) for path in input_files})
    p['identity_sha256'] = digest(p)
    write(PLAN, p)


class Labels:
    def __init__(self):
        with np.load(ARRAY, allow_pickle=False) as data:
            self.table = {key: data[key] for key in ('index','episode_index','frame','residual','support')}
        assert self.table['index'].tolist() == list(range(FIRST,LAST))
        residual = self.table['residual']
        supported = self.table['support'] > 0
        active = np.linalg.norm(residual, axis=-1) >= 2.
        values = [np.maximum(residual[:,j][supported[:,j] & active[:,j]].std(axis=0),.1) for j in range(len(OFFSETS))]
        self.scale = torch.tensor(np.asarray(values), device='cuda')

    def get(self, index, item):
        row = index - FIRST
        assert self.table['index'][row] == index
        assert (self.table['episode_index'][row],self.table['frame'][row]) == (item['episode_index'],item['current_index'])
        y = torch.as_tensor(self.table['residual'][row], device='cuda')
        available = torch.as_tensor(self.table['support'][row] > 0, device='cuda')
        return y, available


def new_head():
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(136)
        torch.cuda.manual_seed_all(136)
        return MotionHead().cuda()


def calibrate(runtime, head, labels, indices, fraction):
    train = Windows('train')
    records = []
    for i in indices:
        item = train.get(i)
        y, m = labels.get(i, item)
        if not bool(m.any()):
            continue
        runtime.train_mode()
        standard, hidden = actor(runtime,item,i)
        aux = losses(head(hidden),y,m,labels.scale)
        norm_action, norm_aux = (float(torch.autograd.grad(x,hidden,retain_graph=True)[0].float().norm()) for x in (standard,aux))
        assert min(norm_action,norm_aux)>0
        records.append(dict(index=i,action=norm_action,aux=norm_aux))
        if len(records)==8:
            break
    assert len(records)==8
    return fraction*median(r['action']/r['aux'] for r in records),records


def step(runtime, head, model_opt, head_opt, windows, labels, index, gain, align, inspect):
    item = windows.get(index)
    assert item['split']=='train'
    runtime.train_mode()
    model_opt.zero_grad(set_to_none=True)
    head_opt.zero_grad(set_to_none=True)
    a,h = actor(runtime,item,index)
    y,mask = labels.get(index,item)
    aux = losses(head(h if align else h.detach()),y,mask,labels.scale)
    proof = None
    if aux is not None and inspect and align:
        d, = torch.autograd.grad(aux,h,retain_graph=True)
        direct = d.float().reshape(2,14,28,2048)
        params = [v for v in runtime.e.transformer.parameters() if v.requires_grad]
        g = torch.autograd.grad(aux,params,allow_unused=True,retain_graph=True)
        proof = dict(current=float(direct[0].norm()), exterior=float(direct[1,:,:14].norm()),
                     future_wrist=float(direct[1,:,14:].norm()),
                     video_LoRA=sum(float(z.float().square().sum()) for z in g if z is not None)**.5)
        assert proof['current']==proof['exterior']==0 and min(proof['future_wrist'],proof['video_LoRA'])>0
    a.backward(retain_graph=aux is not None and align)
    if aux is not None:
        assert torch.isfinite(aux)
        (gain*aux).backward()
        head_opt.step()
    video = None
    if item['future_valid'].all():
        video = runtime.video_training_pass(item['current'],item['future_rgb'],110000+index)
        video.backward()
        assert torch.isfinite(video)
    norm = torch.nn.utils.clip_grad_norm_([p for p in runtime.model.parameters() if p.requires_grad],1.)
    assert torch.isfinite(norm) and torch.isfinite(a)
    model_opt.step()
    return dict(step=index+1,key=item['key'],action=float(a.detach()),video=float(video.detach()) if video is not None else None,
                aux=float(aux.detach()) if aux is not None else None,gradient=proof)


@torch.no_grad()
def validate(rt, head, labels, rows):
    val=Windows('validation')
    rt.model.eval()
    estimates, errors = [], []
    for i,row in enumerate(rows):
        item=val.at(row)
        current=item['current'];seed=136000+i
        hidden, meta=rt.action_conditioning_pass(current,seed)
        assert not meta['GT_future_in_condition']
        estimates.append(head(hidden[17]).cpu().numpy())
        action=normalized_actions(rt.predict_action(current,seed),rt.adapter.stats)
        error=np.abs(action[:,:6]-item['actions'][:,:6])[item['action_mask'][:,:6].astype(bool)]
        errors.append(float(error.mean()))
    estimates=np.stack(estimates)
    scale=labels.scale.cpu().numpy()
    metrics={}
    for j,offset in enumerate(OFFSETS):
        truth,valid=target(rows,offset)
        selected=estimates[:,j]
        status=np.linalg.norm(truth[valid],axis=-1)>=2.
        order=np.argsort(-selected[...,2][valid],kind='stable')
        metrics[offset]=dict(**measure(selected[...,:2]*scale[j],truth,valid,rows),
                             motion_logit_average_precision=average_precision(status[order]))
    return dict(rows=len(rows),episodes=len({row['episode_index'] for row in rows}),action_MAE=mean(errors),target=metrics)


def check_resume(rt, head, opt, head_opt, windows, rows, p):
    original = io.BytesIO()
    outer = payload(rt,opt,p['train'][-1]+1,windows.coverage_report(),p,include_optimizer=True)
    torch.save(outer,original)
    expected_native = state(rt,opt)
    head_state=cpu_copy(head.state_dict())
    head_optim=cpu_copy(head_opt.state_dict())
    obs=Windows('validation').at(rows[0])['current']
    expected=rt.predict_action(obs,7)
    with torch.no_grad():
        next(q for q in rt.model.parameters() if q.requires_grad).add_(.01)
        next(iter(opt.state.values()))['exp_avg'].add_(.01)
        next(head.parameters()).add_(.01)
        next(iter(head_opt.state.values()))['exp_avg'].add_(.01)
        torch.rand(3,device='cuda')
    original.seek(0)
    load_memory(original,rt,p,opt)
    head.load_state_dict(head_state);head_opt.load_state_dict(head_optim)
    assert same_values(expected_native,state(rt,opt))
    assert same_values(head_state,cpu_copy(head.state_dict())) and same_values(head_optim,cpu_copy(head_opt.state_dict()))
    assert np.array_equal(expected,rt.predict_action(obs,7))
    return True


def run():
    dev=allocation()
    assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=read(PLAN);assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(k)==v for k,v in p['sources'].items()) and sha(DECISION)==p['eligibility_sha256']
    result=BASE/f'MATCHED_GPU_{os.environ["SLURM_JOB_ID"]}';result.mkdir()
    native=native_plan();assert native['checkpoint_sha256']==p['native']
    labels=Labels();rows=read(TARGETS)['dataset']['validation']
    assert len(rows)==142
    rt=restore(result/'calibration',native);w,calibration=calibrate(rt,new_head(),labels,p['calibration'],p['weight_fraction'])
    assert np.isfinite(w) and w>0
    del rt;gc.collect();torch.cuda.empty_cache()
    stats={}
    for arm in ARMS:
        rt=restore(result/arm,native);head=new_head();opt=optimizer(rt)
        source, checkpoint=pinned_model('none');data=load(checkpoint['receipt'],rt,source,opt)
        assert data['step']==FIRST and data['coverage']['split']=='train'
        del data
        auxiliary_opt=torch.optim.AdamW(head.parameters(),lr=2e-4,weight_decay=.001)
        train=Windows('train');values=[];gradient=None
        for i in p['train']:
            row=step(rt,head,opt,auxiliary_opt,train,labels,i,w,arm==ARMS[1],gradient is None)
            gradient=gradient or row['gradient']
            values.append(row)
            if (i+1-FIRST)%16==0:
                write(result/'progress.json',dict(utc=now(),arm=arm,step=i+1))
                print('MATCHED_LOCAL_TRACK_UPDATES',arm,i+1,flush=True)
        assert (gradient is not None)==(arm==ARMS[1])
        validation=validate(rt,head,labels,rows)
        assert validation['rows']==142 and validation['episodes']==71
        stats[arm]=dict(updates=values,gradient=gradient,validation=validation,
                        checkpoint_roundtrip=check_resume(rt,head,opt,auxiliary_opt,train,rows,p),online_teacher=rt.teacher is not None)
        del rt,head,opt,auxiliary_opt;gc.collect();torch.cuda.empty_cache()
    write(result/'completed.json',dict(utc=now(),job=os.environ['SLURM_JOB_ID'],node=dev['NodeList'],plan_sha256=p['identity_sha256'],
          status='matched_wrist_tracking_qualification',results=stats,weight=w,calibration=calibration,Plus_frames=0,new_rollouts=0,
          new_shared_checkpoints=0))


if __name__=='__main__':
    cli=ArgumentParser();cli.add_argument('--freeze',action='store_true')
    freeze() if cli.parse_args().freeze else run()
