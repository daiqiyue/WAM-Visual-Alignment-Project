"""Align stable external reader positions to frozen clean-temporal prototypes."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from v6.data import Windows
from v33.common import digest, now, sha, write
from v107_action_key_main.common import assert_training_allowed
from v216_contact_direct.live_readback import json_lines
from v227_clean_metric_geometry.depth import read
from v325_temporal_background_causality.slots import INDICES
from v331_current_spatial_edges import audit, evaluate, train
from v368_clean_robust_background import fit


BASE = Path(__file__).resolve().parent
OUT = BASE / 'development'
PLAN = BASE / 'plan.json'
EXTERNAL = INDICES['current_external']
TABLE = fit.BASE / 'clean_external_atlas.npz'
CAP = .20
BASE_CALIBRATE = train.calibrate
BASE_VALIDATE = train.validate


def spatial_loss(memory, targets):
    prototypes, weights = targets
    assert len(memory) == len(prototypes) == 8 and weights.shape == (196,)
    indices = torch.as_tensor(EXTERNAL, device=memory[0].device)
    measurements = []
    for m, template in zip(memory, prototypes, strict=True):
        selected = m[:, indices].float().squeeze(0)
        assert selected.shape == template.shape == (196, 2048)
        cos = F.cosine_similarity(selected, template, dim=-1)
        measurements.append(((1-cos)*weights).sum())
    costs = torch.stack(measurements)
    return costs.mean(), costs


def gradient_support(grads):
    counts = []
    not_selected = np.setdiff1d(np.arange(784), EXTERNAL)
    for g in grads:
        assert g is not None
        assert torch.count_nonzero(g[:, not_selected]) == 0
        count = int((g[:, EXTERNAL].abs().sum(-1) > 0).count_nonzero())
        assert count > 0
        counts.append(count)
    return counts


def fixture():
    torch.set_num_threads(1)
    memory = [torch.randn(1, 784, 2048, generator=torch.Generator().manual_seed(370+i),
                          requires_grad=True) for i in range(8)]
    target = [torch.ones(196,2048)]*8
    weights = torch.zeros(196)
    weights[2:10] = .125
    score, per = spatial_loss(memory, (target, weights))
    assert per.shape == (8,) and gradient_support(torch.autograd.grad(score,memory)) == [8]*8


def prepare():
    assert_training_allowed()
    fixture()
    source = train.checked()
    dataset = Windows('train')
    assert len(dataset.episodes) == 308 and len(Windows('validation').episodes) == 71
    ep = {r['episode_index']:r for r in dataset.episodes}
    bank = defaultdict(list)
    for record in source['schedule']:
        w = record['window']
        row = ep[w['episode_index']]
        assert row['split'] == w['split'] == 'train' and row['task_index'] == w['task_index']
        phase = min(2, 3*w['frame']//row['length'])
        bank[w['task_index'],phase].append(record)
    selection = []
    for task in range(10):
        used = set()
        for phase in range(3):
            ordered = sorted(bank[task,phase],key=lambda r: digest(['static-v370',task,phase,r['window']]))
            taken = 0
            for row in ordered:
                episode = row['window']['episode_index']
                if episode in used:
                    continue
                used.add(episode)
                selection.append(dict(task=task,phase=phase,**row))
                taken += 1
                if taken == 2:
                    break
            assert taken == 2
    assert len(selection) == len({r['window']['episode_index'] for r in selection}) == 60
    atlas_result = read(fit.BASE/'verified.json')
    assert atlas_result['plus_inputs'] == 0 and atlas_result['artifact_sha256'] == sha(TABLE)
    source_screen = fit.BASE / 'screen_plan.json'
    assert read(source_screen)['checkpoint'] == source['checkpoint']['receipt']['sha256']
    script_names = ('GPU.sbatch','AUDIT_CPU.sbatch','DEVELOPMENT_CPU.sbatch','DEVELOPMENT_GPU.sbatch')
    paths = (Path(__file__), Path(train.__file__), Path(evaluate.__file__), train.PLAN, TABLE,
             fit.PLAN, fit.BASE/'verified.json', source_screen, *(BASE/name for name in script_names))
    p = {k:source[k] for k in ('checkpoint','anchor_plan','control','validation_indices','cases','protocol','schedule','calibration')}
    p.update(utc=now(), original_clean_only=True, no_plus_in_fit_or_selection=True, native_784=True,
             teacher_only_in_loss=True, teacher_seed_rule='881000 + episode index', teacher_windows=selection,
             no_rgb_or_latent_augmentation=True, auxiliary_video_fraction=CAP,
             method='Frozen native external current prototypes per position from six clean windows per task',
             sources={str(f):sha(f) for f in paths})
    p['identity_sha256']=digest(p)
    assert not PLAN.exists()
    write(PLAN,p)
    print('STATIC_FEATURE_PLAN',p['identity_sha256'],len(selection),len(p['schedule']),flush=True)


class TeacherBank:
    def __init__(self):
        self.targets = {}

    @torch.no_grad()
    def fit(self,runtime,plan):
        if self.targets:
            return
        from v67_arps.utils import fingerprint

        runtime.model.eval()
        before=fingerprint(runtime.model)
        assert before==plan['checkpoint']['fingerprint'] and runtime.teacher is None
        indices=torch.as_tensor(EXTERNAL,device='cuda')
        with np.load(TABLE,allow_pickle=False) as raw:
            masks=raw['allowed']; instructions=raw['instructions'].tolist()
        data=Windows('train')
        grouped=defaultdict(list)
        for row in plan['teacher_windows']:
            grouped[row['task']].append(row)
        for task, windows in grouped.items():
            weight=cv2.resize(masks[task].astype(np.float32),(14,14),interpolation=cv2.INTER_AREA).ravel()
            assert np.isfinite(weight).all() and weight.sum()>0
            weight=torch.from_numpy(weight/weight.sum()).cuda()
            blocks=[]
            for row in windows:
                item=data.at(row['window'])
                assert item['split']=='train' and item['key']==row['key']
                current=item['current']
                assert current.instruction==instructions[task]
                seed=881000+row['window']['episode_index']
                values, meta=runtime.action_conditioning_pass(current,seed)
                assert not meta['GT_future_in_condition'] and meta['camera_order']==['external','wrist']
                mem=runtime.memories(values,current)
                blocks.append(torch.stack([F.normalize(m[:,indices].float().squeeze(0),dim=-1) for m in mem]))
            assert len(blocks)==6
            prototype=F.normalize(torch.stack(blocks).mean(0),dim=-1)
            assert prototype.shape==(8,196,2048) and not prototype.requires_grad
            self.targets[instructions[task]]=(prototype,weight)
        assert len(self.targets)==10 and fingerprint(runtime.model)==before
        print('REAL_STATIC_TEACHER_BANK',len(plan['teacher_windows']),len(self.targets),flush=True)

    def __call__(self,current):
        return self.targets[current.instruction]


def calibrate(runtime,targets,p):
    targets.fit(runtime,p)
    return BASE_CALIBRATE(runtime,targets,p)


def validate(runtime,targets,p,**kwargs):
    targets.fit(runtime,p)
    return BASE_VALIDATE(runtime,targets,p,**kwargs)


def step(rt,opt,data,record,targets,weight,enabled,inspect=False):
    index=record['index']
    item=data.at(record['window'])
    assert item['split']=='train' and item['key']==record['key']
    rt.train_mode()
    opt.zero_grad(set_to_none=True)
    action,memories=train.actor_memory(rt,item,index)
    auxiliary=gradient=scale=grad_norms=None
    action.backward(retain_graph=enabled)
    if enabled:
        auxiliary,_=spatial_loss(memories,targets(item['current']))
        video_params=[p for p in rt.e.transformer.parameters() if p.requires_grad]
        requested=[*memories,*video_params] if inspect else video_params
        extra=torch.autograd.grad(weight*auxiliary,requested,allow_unused=True)
        if inspect:
            cells=gradient_support(extra[:8])
            extra=extra[8:]
    video=None
    if item['future_valid'].all():
        cost=rt.video_training_pass(item['current'],item['future_rgb'],110000+index)
        cost.backward()
        video=float(cost.detach())
    if enabled:
        usual, added=train.norms([p.grad for p in video_params]), train.norms(extra)
        assert usual>0 and np.isfinite(added)
        scale=min(1.,CAP*usual/added) if added else 1.
        with torch.no_grad():
            for p,g in zip(video_params,extra,strict=True):
                if g is None:
                    continue
                if p.grad is None:
                    p.grad=g.detach()*scale
                else:
                    p.grad.add_(g,alpha=scale)
        grad_norms=[usual,added,scale*added]
        if inspect:
            assert 0<scale*added<=CAP*usual+1e-8
            gradient=dict(video_lora=scale*added,current_cells=cells,future_direct_zero=True,auxiliary_video_only=True)
    clip=torch.nn.utils.clip_grad_norm_([p for p in rt.model.parameters() if p.requires_grad],1.)
    assert torch.isfinite(clip) and torch.isfinite(action)
    opt.step()
    return dict(step=index+1,key=item['key'],action=float(action.detach()),video=video,
                spatial=None if auxiliary is None else float(auxiliary.detach()),gradient=gradient,video_gradient_norms=grad_norms)


def verify(smoke,full):
    rows=json_lines(BASE/f'GPU_{full}_full/updates.jsonl')
    assert len(rows)==5000 and rows[3]['gradient']['auxiliary_video_only']
    assert all(0<=r['video_gradient_norms'][2]<=CAP*r['video_gradient_norms'][0]+1e-8 for r in rows[3:])
    audit.verify(smoke,full)


def dispatch(job):
    original = evaluate.shared.submit

    def submit_score(args):
        assert Path(args[-3]) == BASE / 'GPU.sbatch' and args[-2] == evaluate.ARM
        return original([*args[:-3], str(BASE / 'DEVELOPMENT_GPU.sbatch'), *args[-2:]])

    with patch.object(evaluate.shared, 'submit', submit_score):
        evaluate.dispatch(job)


@contextmanager
def branch():
    with (patch.multiple(train,BASE=BASE,PLAN=PLAN,teacher_model=TeacherBank,calibrate=calibrate,validate=validate,step=step),
          patch.multiple(train.objective,spatial_loss=spatial_loss,gradient_support=gradient_support),
          patch.multiple(evaluate,BASE=BASE,OUT=OUT,REGISTRY=OUT/'registry.json')):
        yield


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','smoke','full','audit','dispatch','score'))
    cli.add_argument('args',nargs='*')
    a=cli.parse_args()
    if a.stage=='prepare':
        prepare()
    else:
        with branch():
            if a.stage=='score':
                assert a.args[0]==evaluate.ARM
                evaluate.score(int(a.args[1]))
            else:
                dict(smoke=lambda:train.run('smoke'),full=lambda j:train.run('full',j),
                     audit=verify,dispatch=dispatch)[a.stage](*a.args)
