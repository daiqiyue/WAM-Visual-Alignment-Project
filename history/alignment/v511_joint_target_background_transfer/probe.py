"""Measure frozen paired-relation targets at identical clean/Plus physical states."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from v33.common import digest, now, sha, write

from . import clip_render


BASE = Path(__file__).resolve().parent
PLAN = BASE/'plan.json'
SOURCE = BASE.parent/'v325_temporal_background_causality/plan.json'
REFERENCE = BASE.parent/'v479_action_key_value/verified.json'
CHECKPOINT = BASE.parent/'v259_gallery_attention/plan.json'
JOINT = BASE.parent/'v506_paired_visual_readout/objective.py'
READERS = (4,5,6,7)


def read(path):
    return json.loads(Path(path).read_text())


def distances(clean,plus):
    """For each camera compare texture drift with the clean movement signal."""
    clean,plus = np.asarray(clean,dtype='float64'),np.asarray(plus,dtype='float64')
    assert clean.shape==plus.shape and clean.shape==(2,2,64,64)
    a,b = clean[1]-clean[0],plus[1]-plus[0]
    a,b = a.reshape(2,-1),b.reshape(2,-1)
    phase = np.sqrt(np.mean(a*a,axis=1))
    appearances = np.sqrt(np.mean(np.square(clean-plus),axis=(2,3)))
    numerator = appearances.mean(axis=0)
    cos_den = np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    return [dict(clean_phase=float(phase[c]),same_state_rms=appearances[:,c].tolist(),
                 drift_over_phase=float(numerator[c]/phase[c]) if phase[c]>1e-10 else None,
                 phase_cosine=float((a[c]*b[c]).sum()/cos_den[c]) if cos_den[c]>1e-10 else None)
            for c in range(2)]


def freeze():
    clip_render.fixture()
    a = np.zeros((2,2,64,64)); a[1]=1
    assert [r['drift_over_phase'] for r in distances(a,a+3)]==[3.,3.]
    assert [r['phase_cosine'] for r in distances(a,a[::-1])]==[-1.,-1.]
    reference,source = read(REFERENCE),read(SOURCE)
    assert len(source['pairs'])==40 and source['leads']==[32,16] and len(reference['rows'])==80
    assert all(sha(f)==h for f,h in (source['sources']|reference['sources']).items())
    checkpoint = read(CHECKPOINT)['source_checkpoint']
    assert source['checkpoint']==checkpoint['receipt']['sha256']
    files = (Path(__file__),Path(clip_render.__file__),SOURCE,REFERENCE,CHECKPOINT,JOINT,BASE/'GPU.sbatch',BASE/'AUDIT.sbatch',
             BASE.parent/'v250_background_pregrasp_replay/render_and_score.py',BASE.parent/'v67_arps/teacher.py',
             BASE.parent/'v66_arps/temporal.py',BASE.parent/'v103_action_key_relation/capture.py')
    plan = dict(utc=now(),render_source=source['identity_sha256'],parts=source['parts'],pairs=source['pairs'],
                checkpoint=checkpoint,readers=READERS,leads=source['leads'],history=clip_render.OFFSETS,
                same_rng_behavior=True,teacher='Original frozen V-JEPA2 with clean train-only normalization. Causal clips use archived simulator observations.',
                metric='Within-camera current readout relation; same-physics drift divided by clean phase RMS, phase-change cosine. Compare teacher to the per-case median across late actors.',
                scope='Fixed exposed background diagnostic cases, old physical actions only; observation artifacts remain on node and no test input reaches fitting.',
                sources={str(f):sha(f) for f in files},optimizer_updates=0,new_scored_rollouts=0,formal_holdout_opened=False)
    plan['identity_sha256'] = digest(plan)
    assert not PLAN.exists()
    write(PLAN,plan)
    print('JOINT_TARGET_BACKGROUND_TRANSFER_LOCKED',plan['identity_sha256'],flush=True)


def checked():
    plan = read(PLAN)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in plan['sources'].items())
    return plan


def render(part,suite,directory):
    clip_render.render(checked(),part,suite,directory)


def measure(part,tmp,out,plan,source,start,state_archive,runtime):
    from v6.checkpoint import rng
    from v34.verify_training import same_values
    from v66_arps.teacher_fields import pool_video_tokens
    from v67_arps.teacher import Teacher
    from v97_temporal_correspondence.objective import native_fields
    from v103_action_key_relation.capture import observe
    from v325_temporal_background_causality import slots
    from v502_key_value_pairing.probe import archived_rows
    from v506_paired_visual_readout.objective import readout_relation
    from wrappers.models import CurrentObservation
    import torch

    prior = archived_rows()
    old = read(slots.parent.OLD_ACTIONS)['rows']
    teacher = Teacher()
    head = runtime.model.action_model
    cache, rows = {},{}

    def model_relations(case,lead,seed,observation,expected,frame):
        key = case,lead,seed
        if key in cache:
            assert np.array_equal(cache[key][2],expected)
            return cache[key][:2]
        incoming = rng()
        with observe(head) as measured:
            action = slots.regional.causal.actions(runtime,observation,seed)
        np.testing.assert_array_equal(action,expected)
        assert all(len(calls)==4 for calls in measured.values())
        actual = []
        for reader in plan['readers']:
            k,v = (measured[reader,kind] for kind in ('k','v'))
            assert torch.equal(k[0][0],v[0][0])
            assert all(torch.equal(s[1],q[0][1]) for q in (k,v) for s in q)
            ks,vs = (native_fields(o[0][1])[:,0] for o in (k,v))
            actual.append(readout_relation(ks,vs)[0].cpu().numpy())
        with np.load(tmp/f'causal_{case}.npz',allow_pickle=False) as clip:
            indices,images = clip[f'{lead}_indices'],clip[f'{lead}_clips']
        assert indices.tolist()==list(teacher.timeline.causal_clip(frame,frame+1))
        assert images.shape==(2,4,256,256,3)
        np.testing.assert_array_equal(images[:,-1],np.stack((observation.image,observation.wrist_image)))
        pixels = teacher.processor(videos=list(images),return_tensors='pt')['pixel_values_videos'].float().cuda()
        assert pixels.shape==(2,4,3,256,256)
        features = pool_video_tokens(teacher.encode(pixels),4,16,8).reshape(1,2,64,1024)
        field = (features-teacher.mean.cuda())/teacher.std.cuda()
        target = readout_relation(field,field)[0].cpu().numpy()
        assert same_values(incoming,rng()) and runtime.teacher is None
        cache[key] = target,np.stack(actual),action
        return cache[key][:2]

    for case in plan['parts'][part]:
        anchor = plan['pairs'][case]
        instruction = start['cases'][case]['actual']['instruction']
        assert instruction==start['cases'][anchor]['actual']['instruction']
        targets,actions,frames = [[],[]],[[],[]],[]
        with np.load(tmp/f'{anchor}.npz',allow_pickle=False) as clean, np.load(tmp/f'{case}.npz',allow_pickle=False) as plus:
            for lead in plan['leads']:
                key = f'{case}:{lead}'
                ref = old[key]
                slots.regional.check_pair((clean,plus),out,anchor,case,lead,ref,source,state_archive)
                frames.append(ref['frame'])
                for j,(name,bundle) in enumerate(((anchor,clean),(case,plus))):
                    obs = CurrentObservation(*(bundle[f'{lead}_{k}'] for k in ('image','wrist','pose')),instruction)
                    expected = prior[key]['actions']['matched_clean' if j==0 else 'native']
                    target,action = model_relations(name,lead,prior[key]['seed'],obs,np.asarray(expected),ref['frame'])
                    targets[j].append(target)
                    actions[j].append(action)
        z1,z2 = (np.stack(items) for items in actions)
        rows[case] = dict(task=old[f'{case}:16']['task'],frames=frames,teacher=distances(*targets),
                          native={str(k):distances(z1[:,i],z2[:,i]) for i,k in enumerate(plan['readers'])})
        print('JOINT_TARGET_BG_CASE',part,case,len(rows),flush=True)
    assert all(not p.requires_grad for p in teacher.model.parameters())
    return rows


def run(part):
    import torch
    from v259_gallery_attention import probe as gallery
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint
    from v325_temporal_background_causality import slots
    from v499_authorized_ice_evaluation.dispatch import live_allocation

    live_allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan,source = checked(),slots.checked()
    assert plan['render_source']==source['identity_sha256']
    _,_,start,state_archive = slots.replay.inputs(source['snapshot'])
    p = gallery.checked()
    assert p['source_checkpoint']==plan['checkpoint']
    job = os.environ['SLURM_JOB_ID']
    out = BASE/f'GPU_{job}'
    out.mkdir()
    with TemporaryDirectory(prefix='cosmos_joint_target_bg_',dir='/tmp') as work, torch.no_grad():
        for suite in ('clean','plus'):
            subprocess.run([sys.executable,'-B','-u','-m','v511_joint_target_background_transfer.probe',
                            'render',part,suite,work],check=True)
        receipts = {str(f):sha(f) for suite in ('clean','plus') for f in (out/suite).glob('*.json')}
        assert len(receipts)==30 and all(source['sources'][source['archive_render'][Path(f).stem]]==h
                                        for f,h in receipts.items())
        rt = slots.regional.restored(out,source,p['source_checkpoint'],p)
        fingerprint = FrozenCheckpointFingerprint()
        assert fingerprint(rt.model)==p['source_checkpoint']['fingerprint']
        rt.model.requires_grad_(False)
        rows = measure(part,Path(work),out,plan,source,start,state_archive,rt)
        assert len(rows)==20 and fingerprint(rt.model)==p['source_checkpoint']['fingerprint']
    write(out/'completed.json',dict(plan=plan['identity_sha256'],job=job,part=part,rows=rows,receipts=receipts,
                                   optimizer_updates=0,new_scored_rollouts=0,plus_fit_inputs=0,
                                   unchanged_actor=True,temporary_images_removed=not Path(work).exists()))


def audit(jobs):
    plan = checked()
    groups,files = {},{}
    for part,job in enumerate(jobs):
        slurm = subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode'],text=True)
        assert f'{job}|COMPLETED|0:0' in slurm.splitlines()
        f = BASE/f'GPU_{job}/completed.json'
        r = read(f)
        assert r['plan']==plan['identity_sha256'] and r['part']==str(part) and r['job']==job
        assert r['optimizer_updates']==r['new_scored_rollouts']==r['plus_fit_inputs']==0
        assert r['unchanged_actor'] and r['temporary_images_removed']
        assert len(r['receipts'])==30 and all(sha(path)==h for path,h in r['receipts'].items())
        assert set(r['rows'])==set(plan['parts'][str(part)]) and not groups.keys()&r['rows'].keys()
        groups.update(r['rows']);files[str(f)]=sha(f)
    assert len(groups)==40
    summary = {}
    for i,view in enumerate(('external','wrist')):
        metrics = {}
        for key in ('drift_over_phase','phase_cosine'):
            values = []
            for row in groups.values():
                teacher = row['teacher'][i][key]
                actor = [entry[i][key] for entry in row['native'].values()]
                if teacher is not None and all(x is not None for x in actor):
                    values.append((teacher,median(actor)))
            assert values and np.isfinite(values).all()
            sign = -1 if key=='drift_over_phase' else 1
            metrics[key] = dict(pairs=len(values),median_teacher=median(a for a,b in values),
                                median_actor=median(b for a,b in values),teacher_better=sum(sign*(a-b)>0 for a,b in values))
        summary[view] = metrics
    out = BASE/'verified.json'
    assert not out.exists()
    write(out,dict(plan=plan['identity_sha256'],sources=files,summary=summary,rows=groups,scored_rollouts=0,optimizer_updates=0))
    print('JOINT_TARGET_BG_VERIFIED',summary,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='mode',required=True)
    stages.add_parser('freeze')
    stages.add_parser('run').add_argument('part',choices=('0','1'))
    r = stages.add_parser('render')
    r.add_argument('part',choices=('0','1'))
    r.add_argument('suite',choices=('clean','plus'))
    r.add_argument('directory')
    stages.add_parser('audit').add_argument('jobs',nargs=2)
    args = vars(parser.parse_args())
    {'freeze':freeze,'render':render,'run':run,'audit':audit}[args.pop('mode')](**args)
