"""Qualify and train clean waypoint-residual alignment on native video tokens."""

from argparse import ArgumentParser
from dataclasses import dataclass
import fcntl
import gc
import json
import os
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from v6.data import Windows
from v33.common import ROOT, SHARED, allocation, digest, now, sha, write
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v84_head_fit.checkpoint import cpu_copy
from v92_checkpoint_io.checkpoint import load, save
from v98_native_relation_qualification.runtime import optimizer
from v100_native_relation_evaluation.inference import pinned_model
from v107_action_key_main.common import assert_training_allowed
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v112_fresh_head_evaluation.budget import used_bytes
from v121_adapter_interpolation import evaluation as reference
from v124_future_noise_medoid.consensus import normalized_actions
from v124_future_noise_medoid.screen import checked as native_plan, restore
from v129_motion_correspondence.qualify import actor
from v136_wrist_local_tracking.qualify import check_resume

from .mine import BASE, FIRST, LAST, OUT as LABELS, measure
from .probe import ARMS, PLAN as PROBE, pool, read
from .residual_targets import DATA, RECEIPT


OUT = BASE / 'production'
PLAN = OUT / 'plan.json'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v137_event_waypoint'
SHORT = 128
TRAIN_BYTES = 230_000_000
EVAL_BYTES = 475_000_000


class WaypointHead(nn.Sequential):
    def __init__(self, views, width=2048):
        super().__init__(nn.Linear(width, 48), nn.GELU(), nn.Flatten(),
                         nn.Linear(len(views)*4*48, 96), nn.GELU(), nn.Linear(96, 3))
        self.views = tuple(tuple(pair) for pair in views)

    def forward(self, h):
        grouped = pool(h)
        selected = torch.stack([grouped[t,c] for t,c in self.views], dim=0).unsqueeze(0)
        return super().forward(F.layer_norm(selected,(selected.shape[-1],)))[0]


def waypoint_loss(prediction, residual, scale):
    return F.smooth_l1_loss(prediction, residual/scale)


def tests(views):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(137)
        h = torch.randn((1,784,12), requires_grad=True)
        reader = WaypointHead(views, width=12)
        target = torch.tensor([.01,-.01,.04])
        loss = waypoint_loss(reader(h),target,torch.full((3,),.01))
        gradient, = torch.autograd.grad(loss,h)
    assert gradient.shape == h.shape
    parts = gradient.reshape(2,14,28,12)
    for t in range(2):
        for c in range(2):
            assert bool(parts[t,:,14*c:14*(c+1)].any()) == ((t,c) in views)
    return {'gradient_only_selected_action_facing_views_and_times': True, 'three_tool_frame_axes': True}


def verified_probe():
    submission = read(BASE/'probe_submission.json')
    j = submission['GPU_job']
    assert observe(j) == ('COMPLETED','0:0')
    path = BASE/f'GPU_{j}/completed.json'
    result = read(path)
    probe = read(PROBE)
    targets = read(LABELS)
    assert result['status']=='verified_clean_event_waypoint_readouts' and result['weights_unchanged']
    assert result['plan_sha256']==probe['identity_sha256'] and result['rollouts']==result['Plus_frames']==result['policy_updates']==0
    val = targets['probe_validation']
    assert result['validation_indices']==probe['validation_indices']==[r['index'] for r in val]
    ground = np.asarray([r['waypoint'] for r in val])
    for name, row in result['results'].items():
        metrics = measure(np.asarray(row['prediction']),ground,val)
        assert np.allclose(metrics['errors'],row['metrics']['errors'],rtol=1e-10,atol=1e-12), name
    baseline = result['results']['pose_task_history']['metrics']['mean_endpoint_error']
    arm, best = min(((name, f) for name,f in result['results'].items() if ARMS[name]),
                    key=lambda pair: pair[1]['metrics']['mean_endpoint_error'])
    assert best['metrics']['mean_endpoint_error']<baseline and best['episode_paired']['bootstrap_95'][-1]<0
    action_path = BASE/'clean_waypoint_action_signal.json'
    action = read(action_path)
    assert observe(action['job'])==('COMPLETED','0:0') and action['source_sha256']==sha(LABELS)
    assert action['waypoint_vs_pose']['bootstrap_95'][-1]<0 and action['Plus_frames']==0
    return dict(arm=arm,views=ARMS[arm],baseline=baseline,best=best['metrics']['mean_endpoint_error'],
                source=str(path),sha256=sha(path),action_path=str(action_path),action_sha256=sha(action_path),native=probe['native'])


def capacity():
    from v130_wrist_feature_guard import recover_storage_shard as wrist
    from v134_wrist_appearance_basis.development import total_capacity
    from v135_video_noise_factorization import development as noise

    previous = total_capacity()
    source = previous['prior']['measured']
    align = ROOT/'alignment'
    finals = [noise.finished_reservation(align/folder,arm) for folder,arm in (
        ('v124_future_noise_medoid/development','future_noise_medoid'),
        ('v128_clean_motion_prior/adaptive_development','adaptive_motion_prior'))]
    released = source['baseline']['medoid'] + source['active_guard_remaining']
    other_noise = max(0,noise.LIMIT-used_bytes(noise.ASSETS)) if noise.PLAN.exists() else 0
    other_wrist = wrist.LIMIT - wrist.original.LIMIT if wrist.LOCK.exists() else 0
    own = max(0,TRAIN_BYTES-used_bytes(ASSETS/'training')) + max(0,EVAL_BYTES-used_bytes(ASSETS/'evaluation'))
    total = previous['projected_bytes'] - released + other_noise + other_wrist + own
    return dict(utc=now(),projected_bytes=total,limit=reference.CAP,admitted=total<=reference.CAP,
                recorded_prior=previous['projected_bytes'],released_only_finished_reservations=released,
                rest_own=own,noise_reservation=other_noise,wrist_extra=other_wrist,finals=finals)


def freeze():
    assert not PLAN.exists()
    qualified=verified_probe()
    targets=read(RECEIPT)
    assert observe(targets['job'])==('COMPLETED','0:0') and targets['clean_train_only']
    assert targets['targets_sha256']==sha(LABELS) and targets['array_sha256']==sha(DATA)
    manifest, protocol=reference.checked()
    assert manifest['historical_native_sha256']==qualified['native']
    control=read(ROOT/'alignment/v129_motion_correspondence/production/plan.json')['control']
    assert control['step']==LAST and sha(control['receipt']['path'])==control['receipt']['sha256']
    with storage_snapshot_lock():
        cap=capacity()
        write(OUT/'capacity.json',cap)
        if not cap['admitted']:
            return False
        files=(Path(__file__),BASE/'TRAIN_GPU.sbatch',BASE/'probe.py',PROBE,LABELS,DATA,RECEIPT,reference.MANIFEST,
               Path(qualified['source']),Path(qualified['action_path']),ROOT/'dataset_split_v3.json',
               ROOT/'alignment/v136_wrist_local_tracking/qualify.py',ROOT/'alignment/v129_motion_correspondence/qualify.py')
        p=dict(utc=now(),native=qualified['native'],readout=qualified,short_steps=SHORT,start=FIRST,target=LAST,
               train=list(range(FIRST,FIRST+SHORT)),calibrate=list(range(FIRST+256,FIRST+336)),gradient_fraction=.15,
               max_short_clean_MAE_ratio=1.05,tests=tests(qualified['views']),sources={str(f):sha(f) for f in files},
               control_10000=control,cases=manifest['case_ids'],protocol=protocol['identity_sha256'],
               training_source='Original clean LIBERO-10 only',evaluation_choice='fixed cumulative 10k endpoint; matched native 10k reused')
        p['identity_sha256']=digest(p)
        write(PLAN,p)
    return True


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert all(sha(k)==v for k,v in p['sources'].items())
    p['readout']['views']=[tuple(pair) for pair in p['readout']['views']]
    assert p['tests']==tests(p['readout']['views'])
    return p


class Targets:
    def __init__(self):
        with np.load(DATA,allow_pickle=False) as f:
            self.values={k:f[k] for k in f.files}
        source=read(LABELS)
        self.train=source['full_train']
        self.validation=source['full_validation']
        assert len(self.train)==LAST-FIRST and len(self.validation)==142
        self.scale=torch.as_tensor(self.values['scale'],device='cuda')

    def get(self, index, item):
        slot=index-FIRST
        meta=self.train[slot]
        assert meta['index']==index and meta['split']==item['split']=='train'
        assert (meta['episode_index'],meta['frame'])==(item['episode_index'],item['current_index'])
        return torch.as_tensor(self.values['train'][slot],device='cuda') if self.values['train_mask'][slot] else None


@dataclass
class Fit:
    rt: object
    head: nn.Module
    model_opt: torch.optim.Optimizer
    head_opt: torch.optim.Optimizer
    data: Windows


def initialize(folder, views):
    rt=restore(folder,native_plan())
    opt=optimizer(rt)
    sources, model=pinned_model('none')
    payload=load(model['receipt'],rt,sources,opt)
    assert payload['step']==FIRST and payload['coverage']['split']=='train'
    del payload
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(137)
        torch.cuda.manual_seed_all(137)
        head=WaypointHead(views).cuda()
    return Fit(rt,head,opt,torch.optim.AdamW(head.parameters(),lr=2e-4,weight_decay=.001),Windows('train'))


def gradients(h, aux, runtime, views):
    d, = torch.autograd.grad(aux,h,retain_graph=True)
    tokens=d.float().reshape(2,14,28,2048)
    norms={f't{t}_camera{c}':float(tokens[t,:,c*14:(c+1)*14].norm()) for t in range(2) for c in range(2)}
    assert all((n>0)==((t,c) in views) for (t,c),n in zip(((0,0),(0,1),(1,0),(1,1)),norms.values(),strict=True))
    tracked=[w for w in runtime.e.transformer.parameters() if w.requires_grad]
    g=torch.autograd.grad(aux,tracked,retain_graph=True,allow_unused=True)
    norms['video_LoRA']=sum(float(x.float().square().sum()) for x in g if x is not None)**.5
    assert norms['video_LoRA']>0
    return norms


def update(fit, labels, index, weight, aligned, inspect):
    rt=fit.rt
    item=fit.data.get(index)
    rt.train_mode()
    fit.model_opt.zero_grad(set_to_none=True)
    fit.head_opt.zero_grad(set_to_none=True)
    action, h=actor(rt,item,index)
    y=labels.get(index,item)
    extra=waypoint_loss(fit.head(h if aligned else h.detach()),y,labels.scale) if y is not None else None
    proof=gradients(h,extra,rt,fit.head.views) if aligned and inspect and extra is not None else None
    action.backward(retain_graph=aligned and extra is not None)
    if extra is not None:
        assert torch.isfinite(extra)
        (weight*extra).backward()
        fit.head_opt.step()
    video=None
    if item['future_valid'].all():
        video=rt.video_training_pass(item['current'],item['future_rgb'],110000+index)
        video.backward()
        assert torch.isfinite(video)
    norm=torch.nn.utils.clip_grad_norm_([v for v in rt.model.parameters() if v.requires_grad],1.)
    assert torch.isfinite(norm) and torch.isfinite(action)
    fit.model_opt.step()
    return dict(step=index+1,key=item['key'],action=float(action.detach()),auxiliary=float(extra.detach()) if extra is not None else None,
                video=float(video.detach()) if video is not None else None,gradient=proof)


def calibrate(fit, labels, p):
    ratios=[]
    for i in p['calibrate']:
        item=fit.data.get(i)
        y=labels.get(i,item)
        if y is None:
            continue
        fit.rt.train_mode()
        action,h=actor(fit.rt,item,i)
        aux=waypoint_loss(fit.head(h),y,labels.scale)
        norms=[float(torch.autograd.grad(loss,h,retain_graph=True)[0].float().norm()) for loss in (action,aux)]
        assert min(norms)>0
        ratios.append(dict(index=i,action=norms[0],waypoint=norms[1]))
        if len(ratios)==8:
            break
    assert len(ratios)==8
    return p['gradient_fraction']*median(row['action']/row['waypoint'] for row in ratios),ratios


@torch.no_grad()
def validate(fit, labels):
    val=Windows('validation')
    fit.rt.model.eval()
    errors=[]
    positions=[]
    selected=[]
    for j,row in enumerate(labels.validation):
        item=val.at(row)
        c=item['current']
        seed=137000+j
        prediction=normalized_actions(fit.rt.predict_action(c,seed),fit.rt.adapter.stats)
        valid=item['action_mask'][:,:6].astype(bool)
        errors.append(float(np.abs(prediction[:,:6]-item['actions'][:,:6])[valid].mean()))
        if labels.values['validation_mask'][j]:
            features,meta=fit.rt.action_conditioning_pass(c,seed)
            assert not meta['GT_future_in_condition']
            predicted=(fit.head(features[17])*labels.scale).cpu().numpy()
            positions.append(predicted)
            selected.append(j)
    assert len(errors)==142 and len(selected)==84 and val.coverage_report()['unique_episodes']==71
    metrics=measure(np.stack(positions),labels.values['validation'][selected],[labels.validation[j] for j in selected])
    return dict(action_MAE=mean(errors),window_action_MAE=errors,waypoint_residual=metrics,windows=len(errors),episodes=71)


def audit_control(rows):
    record=read(ROOT/'alignment/v107_action_key_main/none_completed.json')
    assert sha(record['result'])==record['sha256']
    path=Path(record['result']).with_name('updates.jsonl')
    with path.open() as stream:
        expected=[r for line in stream if FIRST<(r:=json.loads(line))['step']<=FIRST+SHORT]
    assert len(rows)==len(expected)==SHORT
    count=sum((r['step'],r['action'],r['video'])==(e['step'],e['action_loss'],e['video_loss']) for r,e in zip(rows,expected,strict=True))
    return dict(matching_updates=count,total=SHORT,exact=count==SHORT,source_sha256=sha(path))


def save_checkpoint(fit, labels, p, job, update_count, evaluation_path):
    guard=dict(p,train=[update_count-1])
    assert check_resume(fit.rt,fit.head,fit.model_opt,fit.head_opt,fit.data,labels.validation,guard)
    with storage_snapshot_lock():
        measured=capacity()
        assert measured['admitted'], measured
        folder=ASSETS/'training'/f'GPU_{job}'
        receipt=save(folder/f'step_{update_count:05d}.pt.gz',fit.rt,fit.model_opt,update_count,
                     fit.data.coverage_report(),p,include_optimizer=True)
        aux=folder/f'auxiliary_{update_count:05d}.pt'
        temp=aux.with_suffix('.partial')
        assert not aux.exists() and not temp.exists()
        state=cpu_copy(fit.head.state_dict()); opt=cpu_copy(fit.head_opt.state_dict())
        torch.save(dict(head=state,optimizer=opt,step=update_count,plan=p['identity_sha256']),temp)
        temp.replace(aux)
        assert used_bytes(ASSETS/'training')<=TRAIN_BYTES
    before=fingerprint(fit.rt.model)
    saved=load(receipt,fit.rt,p,fit.model_opt)
    aux_state=torch.load(aux,weights_only=True)
    assert before==fingerprint(fit.rt.model) and saved['step']==update_count
    assert same_values(state,aux_state['head']) and same_values(opt,aux_state['optimizer'])
    return dict(step=update_count,receipt=receipt,auxiliary=str(aux),auxiliary_sha256=sha(aux),fingerprint=before,
                full_restore_exact=True,validation=str(evaluation_path),validation_sha256=sha(evaluation_path))


def run():
    dev=allocation()
    assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    p=checked()
    job=os.environ['SLURM_JOB_ID']
    out=OUT/f'GPU_{job}'
    out.mkdir()
    labels=Targets()
    views=p['readout']['views']
    calibration=initialize(out/'calibration',views)
    weight, ratios=calibrate(calibration,labels,p)
    assert np.isfinite(weight) and weight>0
    del calibration;gc.collect();torch.cuda.empty_cache()
    control=initialize(out/'readout_only',views)
    native_rows=[update(control,labels,i,weight,False,False) for i in p['train']]
    source=audit_control(native_rows)
    original=validate(control,labels)
    assert check_resume(control.rt,control.head,control.model_opt,control.head_opt,control.data,labels.validation,p)
    del control;gc.collect();torch.cuda.empty_cache()
    fit=initialize(out/'align',views)
    with (out/'updates.jsonl').open('x',buffering=1) as stream:
        proof=None
        for i in p['train']:
            row=update(fit,labels,i,weight,True,proof is None)
            proof=proof or row['gradient']
            stream.write(json.dumps(row)+'\n')
        candidate=validate(fit,labels)
        assert check_resume(fit.rt,fit.head,fit.model_opt,fit.head_opt,fit.data,labels.validation,p)
        eligible=bool(proof) and source['exact'] and candidate['action_MAE']<=p['max_short_clean_MAE_ratio']*original['action_MAE']
        write(out/'short_qualification.json',dict(utc=now(),job=job,plan_sha256=p['identity_sha256'],retained=SHORT,
            baseline=original,aligned=candidate,gradient=proof,calibration=ratios,weight=weight,
            exact_matched_control=source,eligible_for_remainder=eligible,Plus_frames=0,rollouts=0))
        if not eligible:
            print('Short comparison needs review; remaining updates were not run.',flush=True)
            return
        checkpoints=[]
        for i in range(FIRST+SHORT,LAST):
            r=update(fit,labels,i,weight,True,False)
            stream.write(json.dumps(r)+'\n')
            point=i+1
            if point%100==0:
                write(out/'progress.json',dict(utc=now(),job=job,step=point,Plus_frames=0))
                print('WAYPOINT_ALIGNMENT',point,r['action'],r['auxiliary'],flush=True)
            if point in (7500,LAST):
                f=out/f'clean_validation_{point}.json'
                write(f,validate(fit,labels))
                checkpoints.append(save_checkpoint(fit,labels,p,job,point,f))
    coverage=fit.data.coverage_report()
    assert coverage['unique_episodes']==308 and coverage['split']=='train' and fit.rt.teacher is None
    write(out/'completed.json',dict(utc=now(),job=job,node=dev['NodeList'],status='full_clean_waypoint_alignment_complete',
         plan_sha256=p['identity_sha256'],coverage=coverage,new_updates=LAST-FIRST,checkpoints=checkpoints,selected=checkpoints[-1],
         teacher_or_aux_in_policy=False,updates_sha256=sha(out/'updates.jsonl'),Plus_data_used=False,new_rollouts=0))


def dispatch():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    OUT.mkdir(exist_ok=True)
    with (OUT/'dispatch.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt=OUT/'submission.json'
        assert not receipt.exists()
        if not PLAN.exists() and not freeze():
            write(OUT/'admission_pending.json',dict(utc=now(),status='waiting_for_capacity'))
            return
        p=checked()
        job=submit(['--time-min=03:00:00',str(BASE/'TRAIN_GPU.sbatch')])
        if not job:
            write(OUT/'admission_pending.json',dict(utc=now(),status='waiting_for_slurm_submission_slot'))
            return
        write(receipt,dict(utc=now(),training_job=job,CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=p['identity_sha256']))


if __name__=='__main__':
    cli=ArgumentParser();cli.add_argument('--dispatch',action='store_true')
    dispatch() if cli.parse_args().dispatch else run()
