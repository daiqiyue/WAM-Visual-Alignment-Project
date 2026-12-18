"""Check the joint visual target on actual clean K/V calls without updating weights."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path

from v33.common import ROOT, digest, sha, write


BASE = Path(__file__).resolve().parent
PLAN = BASE/'plan.json'
REFERENCE = BASE.parent/'v103_action_key_relation/plan.json'
MODEL = BASE.parent/'v259_gallery_attention/plan.json'
LAYERS = (4,5,6,7)


def read(path):
    return json.loads(Path(path).read_text())


def freeze():
    assert not PLAN.exists()
    samples = read(REFERENCE)['samples']['validation']
    assert len(samples)==20 and len({r['spec']['episode_index'] for r in samples})>=10
    assert all(r['spec']['split']=='validation' for r in samples)
    sources = (Path(__file__),BASE/'objective.py',BASE/'GPU.sbatch',REFERENCE,MODEL,ROOT/'dataset_split_v3.json',
               BASE.parent/'v103_action_key_relation/capture.py',BASE.parent/'v97_temporal_correspondence/objective.py',
               BASE.parent/'v67_arps/teacher.py')
    plan = dict(samples=samples,checkpoint=read(MODEL)['source_checkpoint'],readers=LAYERS,
                teacher='Frozen V-JEPA2, current and strictly past clean frames only, two views, fixed 8x8 nominal centers.',
                tests=['aligned Vs value-only permutation with same marginals','joint permutation with teacher order matched',
                       'nonzero gradients on both original projections and their real input','exact action parity with observer',
                       'same model and frozen-teacher tensors after readout'],
                optimizer_updates=0,new_rollouts=0,plus_inputs=0,holdout_accessed=False,
                sources={str(f):sha(f) for f in sources})
    plan['identity_sha256'] = digest(plan)
    write(PLAN,plan)
    print('PAIRED_VISUAL_READOUT_LOCKED',plan['identity_sha256'],flush=True)


def run():
    import numpy as np
    import torch
    from v6.checkpoint import rng
    from v6.data import Windows
    from v34.verify_training import same_values
    from v66_arps.teacher_fields import pool_video_tokens
    from v67_arps.teacher import Teacher
    from v97_temporal_correspondence.objective import native_fields
    from v103_action_key_relation.capture import observe, projections
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as regional
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint
    from v499_authorized_ice_evaluation.dispatch import live_allocation

    from .objective import fixture, nearest_controls, paired_loss

    live_allocation()
    assert torch.cuda.is_available() and 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    tests = fixture()
    plan = read(PLAN)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(f)==h for f,h in plan['sources'].items())
    job = os.environ['SLURM_JOB_ID']
    out = BASE/f'GPU_{job}'
    out.mkdir()
    spec = gallery.checked()
    point = spec['source_checkpoint']
    assert point==plan['checkpoint']
    rt = regional.restored(out,{'checkpoint':point['receipt']['sha256']},point,spec)
    stamp = FrozenCheckpointFingerprint()
    assert stamp(rt.model)==point['fingerprint'] and rt.teacher is None
    rt.model.requires_grad_(False)
    frozen = Teacher()
    head = rt.model.action_model
    modules = projections(head)
    data = Windows('validation')
    measurements = []
    for ordinal,row in enumerate(plan['samples']):
        index = row['index']
        item = data.get(index)
        assert data.spec(index)==row['spec'] and item['split']=='validation'
        current, frame = item['current'], item['current_index']
        table, frames = data.episode(item['episode_index'])
        past = frozen.timeline.causal_clip(frame,len(table))
        assert len(past)==4 and past[-1]==frame and max(past)<=frame
        assert np.array_equal(current.image,frames['image'][frame]) and np.array_equal(current.wrist_image,frames['wrist_image'][frame])
        incoming = rng()
        with torch.no_grad():
            clips = [frames[name][list(past)] for name in ('image','wrist_image')]
            pixels = frozen.processor(videos=clips,return_tensors='pt')['pixel_values_videos'].float().cuda()
            assert pixels.shape==(2,4,3,256,256)
            teacher = pool_video_tokens(frozen.encode(pixels),4,16,8).reshape(1,2,64,1024)
            teacher = ((teacher-frozen.mean.cuda())/frozen.std.cuda()).detach()
        assert same_values(incoming,rng()) and rt.teacher is None
        seed = 506000+index
        with torch.no_grad():
            if ordinal==0:
                baseline = rt.predict_action(current,seed)
            with observe(head) as records:
                actions = rt.predict_action(current,seed)
        assert all(len(values)==4 for values in records.values())
        if ordinal==0:
            np.testing.assert_array_equal(actions,baseline)
        rows = []
        for layer in LAYERS:
            source,k = records[layer,'k'][0]
            source_v,v = records[layer,'v'][0]
            assert torch.equal(source,source_v) and all(torch.equal(k,x[1]) for x in records[layer,'k'])
            assert all(torch.equal(v,x[1]) for x in records[layer,'v'])
            k_field, v_field = (native_fields(x)[:,0] for x in (k,v))
            view = []
            for cam in (0,1):
                out_values = nearest_controls(k_field[:,cam:cam+1],v_field[:,cam:cam+1],teacher[:,cam:cam+1])
                assert all(torch.isfinite(t) for t in out_values.values())
                torch.testing.assert_close(out_values['aligned'],out_values['joint_reindex'],rtol=0,atol=5e-6)
                view.append({n:float(value) for n,value in out_values.items()})
            evidence = None
            if ordinal==0:
                shared = source.detach().clone().requires_grad_()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    read_k,read_v = (modules[layer,which](shared) for which in ('k','v'))
                assert torch.equal(read_k.detach(),k) and torch.equal(read_v.detach(),v)
                loss = paired_loss(native_fields(read_k)[:,0],native_fields(read_v)[:,0],teacher)
                gk,gv,gm = torch.autograd.grad(loss,(read_k,read_v,shared))
                assert all(torch.isfinite(g).all() and g.float().norm()>0 for g in (gk,gv,gm))
                evidence = dict(k=float(gk.float().norm()),v=float(gv.float().norm()),native_input=float(gm.float().norm()))
            rows.append(dict(layer=layer,external=view[0],wrist=view[1],gradient_check=evidence))
        measurements.append(dict(window=index,episode=item['episode_index'],frame=frame,teacher_clip=list(past),readers=rows))
        print('PAIRED_CLEAN_WINDOW',ordinal+1,index,flush=True)
    assert stamp(rt.model)==point['fingerprint'] and all(not p.requires_grad for p in frozen.model.parameters())
    write(out/'completed.json',dict(plan=plan['identity_sha256'],job=job,tests=tests,windows=measurements,
                                   optimizer_updates=0,new_rollouts=0,plus_inputs=0,real_actor_unchanged=True))


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('freeze','run'))
    {'freeze':freeze,'run':run}[parser.parse_args().phase]()
