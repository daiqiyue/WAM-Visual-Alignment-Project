"""Fit a clean phase-specific position readout with a shuffled alignment control."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from research_week_20261204.background_carry_correction.early_visual import RetryRangeFile
from research_week_20261204.camera_geometry_gate.qualify import ALIGN, read, sha, write
from research_week_20261204.local_grasp_likelihood.geometry import OFFSETS, fit, predict, target_density
from research_week_20261204.scene_visual.vision import estimate, features
from .plan import HERE, PLAN, WEEK


SCENE = WEEK/'scene_visual/GPU_7557977'
RAW = ALIGN/'v318_original_grasp_events/plan.json'
VISUAL = WEEK/'grasp_offset_transfer/visual_fit.py'
MODEL = ALIGN/'assets/facebook/dinov2-with-registers-base'
FIT_LOCK = HERE/'fit_execution.json'
METHODS = ('initial','current','phase','shuffled')


def freeze():
    assert not FIT_LOCK.exists()
    plan = read(PLAN)
    assert plan['plus_training_inputs']==plan['plus_scores_read']==0
    assert all(sha(Path(p))==h for p,h in plan['sources'].items())
    paths = (Path(__file__),HERE/'FIT.sbatch',HERE/'protocol.md',PLAN,RAW,SCENE/'models.json',
             SCENE/'verified.json',SCENE/'validation_predictions.json', VISUAL,
             MODEL/'config.json',MODEL/'model.safetensors',ALIGN/'v142_projected_grasp/completed.json',
             ALIGN/'v315_raw_camera_probe_recovery/extract.py',WEEK/'local_grasp_likelihood/geometry.py',
             WEEK/'scene_visual/vision.py',WEEK/'background_carry_correction/early_visual.py')
    source = read(SCENE/'verified.json')
    assert (source['train'],source['val'])==(308,70)
    assert all(sha(p)==source['assets'][str(p)] for p in (SCENE/'models.json',SCENE/'validation_predictions.json'))
    write(FIT_LOCK,dict(sources={str(p):sha(p) for p in paths}, methods=list(METHODS),plus_training_inputs=0,
                         phase_grid_extent_cm=4, phase_noise_rule='Shuffle phase feature within task and target.'))
    print('Frozen phase head comparison',sha(FIT_LOCK),flush=True)


def capture(raw, frame, vision):
    from research_week_20261204.grasp_offset_transfer.visual_fit import IMAGE_KEYS, sha_frame

    pixels = [np.ascontiguousarray(raw[f'obs/{name}'][frame][::-1,::-1]) for name in IMAGE_KEYS]
    pose = np.r_[raw['obs/ee_states'][frame],raw['obs/gripper_states'][frame]].astype(np.float32)
    assert pixels[0].shape==pixels[1].shape==(128,128,3) and pose.shape==(8,)
    return vision.grid(pixels),pose,sha_frame(np.stack(pixels),pose)


def collect(rows, vision, calibration, scene):
    import h5py

    metadata=read(RAW)['tasks']
    by_task=defaultdict(list)
    for row in rows:
        by_task[row['task']].append(row)
    output, hashes, traffic = [], {}, {}
    archive_validation=read(SCENE/'validation_predictions.json')
    for task, items in sorted(by_task.items()):
        config=metadata[str(task)]
        assert 'libero_10' in config['url'].lower() and 'libero-plus' not in config['url'].lower()
        mapping={r['episode']:r for r in config['records']}
        targets=scene[str(task)]
        order={r['name']:j for j,r in enumerate(targets)}
        with RetryRangeFile(config['url'],byte_limit=512*1024**2) as stream,h5py.File(stream,'r') as records:
            for r in sorted(items,key=lambda a:a['episode']):
                eid=r['episode']
                scope=mapping[eid]
                assert scope['split']==r['split'] and scope['raw_demo']==r['raw_demo']
                raw=records['data'][scope['raw_demo']]
                zero,origin,first_hash=capture(raw,0,vision)
                current,pose,late_hash=capture(raw,r['frame'],vision)
                camera=calibration[task]
                anchors=estimate(zero,origin,camera,targets,'dino')
                j=order[r['target']]
                if r['split']=='validation':
                    expected=archive_validation[str(eid)]['dino'][j]
                    np.testing.assert_allclose(anchors[j],expected,rtol=0,atol=2e-6)
                grid=anchors[j]+OFFSETS
                first=features(zero,origin,camera,grid)
                late=features(current,pose,camera,grid)
                assert first.shape==late.shape==(81,64)
                label=target_density(grid,np.asarray(r['xyz'])[None])[0]
                output.append(dict(r, initial=anchors[j], grid=grid, current=late, difference=late-first, label=label))
                hashes[str(eid)]=dict(first=first_hash,later=late_hash,frame=r['frame'])
            traffic[str(task)]=stream.downloaded
        print('Read original clean phase pair',task,len(items),flush=True)
    return output,hashes,traffic


def heads(train):
    order=sorted(range(len(train)),key=lambda i:sha256(f"phase/{train[i]['episode']}".encode()).digest())
    swapped=np.empty(len(train),dtype=int)
    swapped[order]=np.roll(order,1)
    assert len(set(swapped))==len(train) and (swapped!=np.arange(len(train))).all()
    late=np.stack([r['current'] for r in train])
    difference=np.stack([r['difference'] for r in train])
    density=np.stack([r['label'] for r in train])
    prior=np.maximum(density.mean(0),1e-12)
    prior=prior/prior.sum()
    designs=dict(current=late,phase=np.concatenate((late,difference),axis=-1),
                 shuffled=np.concatenate((late,difference[swapped]),axis=-1))
    return dict(prior=prior.tolist(), heads={k:fit(x,density,prior) for k,x in designs.items()})


def score(row, model):
    late=row['current']
    together=np.column_stack((late,row['difference']))
    prior=np.asarray(model['prior'])
    estimates={'initial':row['initial']}
    for arm in METHODS[1:]:
        values=late if arm=='current' else together
        estimates[arm]=predict(values,prior,model['heads'][arm])@row['grid']
    target=np.asarray(row['xyz'])
    delta={k:100*np.linalg.norm(x[:2]-target[:2]) for k,x in estimates.items()}
    return dict(episode=row['episode'],task=row['task'],target=row['target'],frame=row['frame'],
                target_xyz=target.tolist(),predictions={k:a.tolist() for k,a in estimates.items()},
                error_xy_cm={a:float(v) for a,v in delta.items()},
                target_inside_grid=bool((np.abs(target[:2]-row['initial'][:2])<=.04).all()))


def summarize(rows):
    return {arm:dict(mean_xy_cm=float(np.mean([r['error_xy_cm'][arm] for r in rows])),
                     over_2cm=sum(r['error_xy_cm'][arm]>2. for r in rows),
                     beats_initial=sum(r['error_xy_cm'][arm]<r['error_xy_cm']['initial'] for r in rows))
            for arm in METHODS}


def run():
    from research_week_20261204.grasp_offset_transfer.visual_fit import Vision, load_calibration, setup

    lock=read(FIT_LOCK)
    assert all(sha(Path(p))==v for p,v in lock['sources'].items())
    allocation=setup()
    out=HERE/f"GPU_{allocation['JobId']}"
    out.mkdir()
    samples=read(PLAN)
    scene=read(SCENE/'models.json')
    vision,calibration=Vision(),load_calibration()
    registered=samples['registered']
    train,train_digests,train_bytes=collect([r for r in registered if r['split']=='train'],vision,calibration,scene)
    by_group=defaultdict(list)
    for row in train:
        by_group[(row['task'],row['target'])].append(row)
    assert set(by_group)=={tuple(r) for r in samples['groups']}
    fitted={group:heads(rows) for group,rows in sorted(by_group.items())}
    checkpoint=out/'heads.json'
    write(checkpoint,dict(lock=sha(FIT_LOCK),groups=[dict(task=k[0],target=k[1],**v) for k,v in fitted.items()]))
    validation,validation_digests,validation_bytes=collect([r for r in registered if r['split']=='validation'],vision,calibration,scene)
    assert train_digests.keys().isdisjoint(validation_digests)
    observed=[score(r,fitted[(r['task'],r['target'])]) for r in validation]
    assert len(observed)==len(validation)==samples['summary']['validation']['examples']
    summary=summarize(observed)
    hashes=out/'frame_hashes.json'
    write(hashes,dict(train=train_digests,validation=validation_digests))
    proof=out/'verified.json'
    write(proof,dict(fit=sha(FIT_LOCK),train_examples=len(train),validation_examples=len(validation),
                    results=summary,rows=observed, plus_training_inputs=0, new_policy_rollouts=0,
                    frames_sha256=sha(hashes),heads_sha256=sha(checkpoint),
                    raw_input_bytes=dict(train=train_bytes,validation=validation_bytes)))
    print(summary,flush=True)


if __name__=='__main__':
    import argparse

    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=('freeze','run'))
    freeze() if cli.parse_args().mode=='freeze' else run()
