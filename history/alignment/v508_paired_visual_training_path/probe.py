"""Check real training graphs and gradient scale without optimizer steps."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path

from v33.common import ROOT, digest, sha, write


BASE = Path(__file__).resolve().parent
PLAN = BASE/'plan.json'
ARCHIVE = BASE.parent/'v103_action_key_relation/plan.json'
MODEL = BASE.parent/'v259_gallery_attention/plan.json'
PRIOR = BASE.parent/'v506_paired_visual_readout/verified.json'


def read(path):
    return json.loads(Path(path).read_text())


def freeze():
    assert not PLAN.exists()
    source = read(ARCHIVE)['samples']['train']
    samples = source[:10]
    assert len(samples)==10 and {r['spec']['task_index'] for r in samples}==set(range(10))
    assert all(r['spec']['split']=='train' for r in samples)
    manifest = read(ROOT/'dataset_split_v3.json')
    clean = {row['episode_index']:row for row in manifest['episodes']}
    assert {clean[row['spec']['episode_index']]['split'] for row in samples}=={'train'}
    files = (Path(__file__),BASE/'losses.py',BASE/'GPU.sbatch',BASE/'AUDIT.sbatch',BASE/'audit.py',ARCHIVE,MODEL,PRIOR,
             ROOT/'dataset_split_v3.json',BASE.parent/'v506_paired_visual_readout/objective.py',
             BASE.parent/'v103_action_key_relation/capture.py',BASE.parent/'v7/runtime.py',BASE.parent/'v67_arps/teacher.py')
    plan = dict(samples=samples,checkpoint=read(MODEL)['source_checkpoint'],readers=[4,5,6,7],full_video_gradient_ordinals=[0,5],
                matched='Same original action FM seed; compare no auxiliary against joint key/value using the same forward.',
                teacher='Frozen V-JEPA2 using only original clean current and past clips. No teacher input at inference.',
                scope='Build training graph and compare gradients. No parameter updates or checkpoint writes.',
                optimizer_updates=0,new_rollouts=0,plus_inputs=0,sources={str(f):sha(f) for f in files})
    plan['identity_sha256'] = digest(plan)
    write(PLAN,plan)
    print('PAIRED_VISUAL_TRAIN_GRAPH_LOCKED',plan['identity_sha256'],flush=True)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in plan['sources'].items())
    return plan


def run():
    import numpy as np
    import torch
    from v6.checkpoint import rng
    from v6.data import Windows
    from v34.verify_training import same_values
    from v66_arps.teacher_fields import pool_video_tokens
    from v67_arps.teacher import Teacher
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as regional
    from v67_arps.utils import fingerprint
    from v499_authorized_ice_evaluation.dispatch import live_allocation

    from .losses import action_and_alignment

    def grad_norm(values):
        present = [g.float() for g in values if g is not None]
        assert present and all(torch.isfinite(g).all() for g in present)
        return sum(float(g.square().sum()) for g in present)**.5

    def compare(a,b):
        a,b = a.float(),b.float()
        norm_a,norm_b = float(a.norm()),float(b.norm())
        assert norm_a>0 and norm_b>0
        assert a.shape==b.shape==(1,784,2048)
        return dict(action=norm_a,alignment=norm_b,ratio=norm_b/norm_a,
                    cosine=float((a*b).sum())/(norm_a*norm_b),
                    action_future=float(a[:,392:].norm()),alignment_future=float(b[:,392:].norm()))

    live_allocation()
    assert torch.cuda.is_available() and 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan = checked()
    job = os.environ['SLURM_JOB_ID']
    out = BASE/f'GPU_{job}'
    out.mkdir()
    spec = gallery.checked()
    point = spec['source_checkpoint']
    assert point==plan['checkpoint']
    runtime = regional.restored(out,{'checkpoint':point['receipt']['sha256']},point,spec)
    assert fingerprint(runtime.model)==point['fingerprint'] and runtime.teacher is None
    teacher = Teacher()
    training = Windows('train')
    head = runtime.model.action_model
    bridge = [v for v in head.bridge.parameters() if v.requires_grad]
    video = [v for v in runtime.e.transformer.parameters() if v.requires_grad]
    assert bridge and video
    evidence = []
    for ordinal,row in enumerate(plan['samples']):
        idx = row['index']
        item = training.get(idx)
        assert training.spec(idx)==row['spec'] and item['split']=='train'
        current = item['current']
        table,frames = training.episode(item['episode_index'])
        step = item['current_index']
        indices = teacher.timeline.causal_clip(step,len(table))
        assert max(indices)==step and len(indices)==4
        assert np.array_equal(current.image,frames['image'][step])
        assert np.array_equal(current.wrist_image,frames['wrist_image'][step])
        incoming = rng()
        pixels = teacher.processor(videos=[frames[n][list(indices)] for n in ('image','wrist_image')],
                                   return_tensors='pt')['pixel_values_videos'].float().cuda()
        with torch.no_grad():
            assert pixels.shape==(2,4,3,256,256)
            current_teacher = pool_video_tokens(teacher.encode(pixels),4,16,8).reshape(1,2,64,1024)
            current_teacher = ((current_teacher-teacher.mean.cuda())/teacher.std.cuda()).detach()
        assert same_values(incoming,rng()) and runtime.teacher is None
        if ordinal==0:
            with torch.no_grad():
                before = runtime.predict_action(current,5080)
        runtime.train_mode()
        feats,mapping = runtime.action_conditioning_pass(current,508000+idx)
        assert not mapping['GT_future_in_condition'] and feats[17].requires_grad
        memories = runtime.memories(feats,current)
        destination = [memories[i] for i in plan['readers']]
        assert all(x.requires_grad for x in destination)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(510000+idx)
            no_aux = action_and_alignment(runtime,memories,item,None)[0].detach()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(510000+idx)
            fm,align = action_and_alignment(runtime,memories,item,current_teacher)
        assert torch.equal(fm.detach(),no_aux)
        assert torch.isfinite(fm) and torch.isfinite(align)
        del no_aux
        actual = torch.autograd.grad(fm,destination,retain_graph=True)
        derivative = torch.autograd.grad(align,destination,retain_graph=True)
        readers = [dict(reader=layer,**compare(a,b)) for layer,a,b in zip(plan['readers'],actual,derivative,strict=True)]
        use_full = ordinal in plan['full_video_gradient_ordinals']
        which = bridge+video if use_full else bridge
        grads = torch.autograd.grad(align,which,allow_unused=True)
        bridge_norm = grad_norm(grads[:len(bridge)])
        video_norm = grad_norm(grads[len(bridge):]) if use_full else None
        assert bridge_norm>0 and (video_norm is None or video_norm>0)
        evidence.append(dict(task=row['spec']['task_index'],index=idx,episode=item['episode_index'],
                             frame=step,clip=list(indices),action_fm=float(fm.detach()),joint_loss=float(align.detach()),
                             actual_action_fm_exact=True,readers=readers,bridge_gradient=bridge_norm,video_lora_gradient=video_norm))
        del feats,memories,destination,actual,derivative,grads,fm,align,current_teacher
        if ordinal==0:
            runtime.model.eval()
            with torch.no_grad():
                after = runtime.predict_action(current,5080)
            np.testing.assert_array_equal(before,after)
        print('PAIRED_TRAIN_GRAPH',ordinal+1,idx,bridge_norm,video_norm,flush=True)
    assert fingerprint(runtime.model)==point['fingerprint'] and all(v.grad is None for v in runtime.model.parameters())
    assert all(not p.requires_grad for p in teacher.model.parameters())
    write(out/'completed.json',dict(plan=plan['identity_sha256'],job=job,rows=evidence,weights_unchanged=True,
                                   physical_action_parity=True,optimizer_updates=0,new_rollouts=0,plus_inputs=0))


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','run'))
    {'freeze':freeze,'run':run}[parser.parse_args().mode]()
