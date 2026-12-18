"""Refit the fixed context detector at the deployed source render resolution."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import ALIGN, read, sha, write
from research_week_20261204.static_context_routing import fit as old


HERE = Path(__file__).resolve().parent
PLAN = HERE / 'execution.json'
SOURCE = HERE.parent / 'GPU_7592859'
AUDIT = HERE.parent / 'render_audit_GPU_7593175/verified.json'
LIVE = HERE.parent / 'development_execution.json'
COUNTS = {'train': 308, 'validation': 70}


def freeze():
    original = read(SOURCE/'verified.json')
    audit = read(AUDIT)
    assert original['episodes'] == COUNTS
    assert original['weights'] == audit['model'] == sha(SOURCE/'weights.json')
    assert audit['paired_original_validation_episodes'] == COUNTS['validation']
    assert read(LIVE)['order'] == read(LIVE)['plus_training_inputs'] == 0
    sources = [Path(__file__), HERE/'protocol.md', HERE/'FIT.sbatch', Path(old.__file__), old.PLAN,
               SOURCE/'verified.json', SOURCE/'weights.json', SOURCE/'frame_hashes.json', AUDIT, LIVE,
               HERE.parent/'render_audit.py', ALIGN/'expanded_plus/environment.py',
               ALIGN/'v318_original_grasp_events/plan.json']
    paths = {str(p): sha(p) for p in sources}
    write(PLAN, dict(sources=paths, source_render_pixels=256, counts=COUNTS, plus_training_inputs=0,
                     dev_execution=sha(LIVE), dev_cases=len(read(LIVE)['cases']), seed=7))
    print('Frozen clean render calibration',sha(PLAN),flush=True)


def render(phase, plan, previous_hashes):
    import h5py
    from expanded_plus.environment import current_observation
    from research_week_20261204.grasp_offset_transfer.visual_fit import sha_frame
    from research_week_20261204.release_orientation.measure import make_pose
    from research_week_20261204.scene_visual.validate import RangeFile, labels
    from libero.libero.envs.env_wrapper import OffScreenRenderEnv

    specs = labels.checked()['tasks']
    records = read(old.PLAN)['records']
    seen, arrays, receipts = set(), {}, []
    for task in range(10):
        spec = specs[str(task)]
        assert 'libero_10' in spec['url'].lower() and 'libero-plus' not in spec['url'].lower()
        rows = [r for r in spec['records'] if str(r['episode']) in previous_hashes]
        pixels = plan['source_render_pixels']
        env = OffScreenRenderEnv(bddl_file_name=spec['bddl'], camera_heights=pixels, camera_widths=pixels)
        env.seed(plan['seed'])
        env.reset()
        try:
            with RangeFile(spec['url'], byte_limit=512*1024**2) as stream, h5py.File(stream,'r') as database:
                values = []
                for row in rows:
                    episode = str(row['episode'])
                    contract = records[episode]
                    assert episode not in seen and row['split'] == contract['split'] == phase
                    assert row['raw_demo'] == contract['raw_demo'] and contract['task'] == task
                    demo = database['data'][row['raw_demo']]
                    pose = np.r_[demo['obs/ee_states'][0],demo['obs/gripper_states'][0]]
                    source = np.ascontiguousarray(demo['obs/agentview_rgb'][0][::-1,::-1])
                    assert sha_frame(source,pose) == previous_hashes[episode]
                    xml = demo.attrs['model_file']
                    xml = xml.decode() if isinstance(xml,bytes) else xml
                    vendor = labels.probe.mine.VENDOR/'libero/libero'
                    env.reset_from_xml_string(labels.probe.relocated(xml,vendor))
                    state = demo['states'][1]
                    observed = env.set_init_state(state)
                    reconstructed = make_pose(observed)
                    assert labels.qualified(reconstructed,pose,spec['limits']), episode
                    high, wrist, proprio = current_observation(observed)
                    assert high.max()>high.min() and wrist.max()>wrist.min(), episode
                    np.testing.assert_allclose(proprio,reconstructed.astype(np.float32),rtol=0,atol=1e-6)
                    if not values:
                        print(phase,'task',task,'first verified camera observation',episode,flush=True)
                    values.append((episode,old.appearance(high)))
                    receipts.append(dict(episode=int(episode), task=task, split=phase,
                                         source_image=previous_hashes[episode], rendered_image=sha_frame(high,pose),
                                         pose_max_abs=float(np.abs(reconstructed-pose).max())))
                    seen.add(episode)
                arrays[task] = values
        finally:
            env.close()
        print(phase,'task',task,'rendered',len(arrays[task]),flush=True)
    assert seen == set(previous_hashes) and len(seen) == COUNTS[phase]
    return arrays, receipts


def fit():
    from bind_egl_cuda import bind_egl_to_current_cuda
    from research_week_20261204.grasp_offset_transfer.visual_fit import setup
    from research_week_20261204.scene_visual.validate import labels

    plan = read(PLAN)
    assert all(sha(Path(p))==h for p,h in plan['sources'].items()) and plan['counts']==COUNTS
    allocation = setup()
    output = HERE/f"GPU_{allocation['JobId']}"
    output.mkdir()
    bind_egl_to_current_cuda(output)
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(ALIGN.parent/'phase1/configs/libero')
    inputs = read(SOURCE/'frame_hashes.json')
    previous = read(SOURCE/'weights.json')
    train, train_receipts = render('train',plan,inputs['train'])
    weights = {m:{} for m in old.METHODS}
    train_scores = {m:[] for m in old.METHODS}
    for task, events in train.items():
        features = tuple(np.stack([v[1][b] for v in events]) for b in range(2))
        for m in old.METHODS:
            frozen_mask = np.asarray(previous['models'][m][str(task)]['patches'])
            assert frozen_mask.shape == (64,) and len(set(frozen_mask))==64
            params, scores = old.fit_reference(features,frozen_mask)
            weights[m][str(task)] = params
            train_scores[m].extend(scores)
    q = read(old.PLAN)['threshold_quantile']
    thresholds = {m:float(np.quantile(s,q,method='higher')) for m,s in train_scores.items()}
    model = output/'weights.json'
    write(model,dict(lock=sha(PLAN),models=weights,thresholds=thresholds,clean_train=COUNTS['train'],
                     plus_training_inputs=0,source_render_pixels=plan['source_render_pixels']))
    validation, val_receipts = render('validation',plan,inputs['validation'])
    original = {str(r['episode']):r for r in read(AUDIT)['rows']}
    scores = []
    for task, events in validation.items():
        fitted = {m:old.pack(weights[m][str(task)]) for m in old.METHODS}
        for episode, desc in events:
            prev = original[episode]
            assert prev['task']==task
            scores.append(dict(episode=int(episode),task=task,
                               old={m:max(prev['score_parts']['rerender256'][m]) for m in old.METHODS},
                               fitted={m:old.score(desc,fitted[m]) for m in old.METHODS}))
    flagged = {m:sum(r['fitted'][m]>thresholds[m] for r in scores) for m in old.METHODS}
    receipts = output/'frames.json'
    write(receipts,dict(train=train_receipts,validation=val_receipts))
    write(output/'verified.json',dict(lock=sha(PLAN),weights=sha(model),frames=sha(receipts),
                                     thresholds=thresholds,flagged=flagged,counts=COUNTS,validation=scores,
                                     threshold_train_quantile=q,encoder_and_actor_updates=0,plus_training_inputs=0))
    print('Native 256 validation flag counts',flagged,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','fit'))
    {'freeze':freeze,'fit':fit}[parser.parse_args().mode]()
