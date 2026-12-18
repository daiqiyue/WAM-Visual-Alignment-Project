"""Measure deployable inputs and offline labels at clean, cross-fitted replan times."""
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch
from v150_clean_demo_physics.range_h5 import RangeFile
from v3.evaluate import Policy
from v499_authorized_ice_evaluation.dispatch import live_allocation
from wrappers.models import CurrentObservation
from research_week_20261204.causal_approach.gate import read, sha
from research_week_20261204.local_grasp_likelihood.geometry import (
    OFFSETS, MODALITIES, descriptors, fit, predict, target_density)
from research_week_20261204.local_grasp_likelihood.run import Extractor, clean_source
from research_week_20261204.motion_direct.export import command

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
ALIGN = WEEK.parent


def train_localizers(ext, task, name, geo, rows, truths, folds):
    proof_file, = (ALIGN/'v320_contact_lead_visual_probe').glob(f'CPU_*_t{task}/completed.json')
    proof = read(proof_file)
    assert sha(proof['archive']) == proof['archive_sha256']
    anchors = []
    with np.load(proof['archive']) as archive:
        images, states = archive['rgb'], archive['states']
    for i, row in enumerate(rows):
        s = row['sample']
        if s['split'] != 'train':
            continue
        ep, frame = s['episode'], s['frame']
        obs = CurrentObservation(*images[i], states[i], name)
        grids, pools = ext.grids(obs, 320000 + 2000*ep + frame, False)
        for m in MODALITIES:
            np.testing.assert_allclose(pools[m], row[m], atol=1e-5, rtol=1e-5)
        anchors.append((ep, states[i], grids, truths[ep, frame, s['target']]))
    params = {}
    for fold in range(5):
        others = sorted((a for a in anchors if folds[str(a[0])] != fold), key=lambda a:a[0])
        xyz = np.array([a[3] for a in others])
        pts = np.median(xyz, axis=0) + OFFSETS
        labels = target_density(pts, xyz)
        prior = labels.mean(0)
        xs = [descriptors(a[2], a[1], geo, pts)[0] for a in others]
        p = dict(prior=prior, points=pts)
        for m in MODALITIES:
            x = np.array([r[m] for r in xs])
            p[m] = fit(x, labels, prior)
            if m == 'dino':
                p['dino_shuffled'] = fit(x, np.roll(labels, 1, axis=0), prior)
        params[fold] = p
    return params


@torch.no_grad()
def main(which):
    job = live_allocation()['JobId']
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    names, truths, old, cameras = clean_source()
    source = ALIGN/'v320_contact_lead_visual_probe/plan.json'
    urls = read(source)['tasks']
    valfile = WEEK/'local_grasp_likelihood/GPU_7549991/clean_readout.json'
    val = read(valfile)
    schedule = read(HERE/'clean_schedule.json')
    refdir = WEEK/'causal_approach/GPU_7551467'
    assert sha(refdir/'windows.csv') == read(refdir/'completed.json')['rows_sha256']
    with (refdir/'windows.csv').open() as f:
        reference = {(int(r['episode']), int(r['frame']), r['method']):float(r['error'])
                     for r in csv.DictReader(f) if r['gate']=='observed'}
    old_policy = read(WEEK/'motion_direct/clean_motion_weights.json')
    out = HERE/('GPU_'+job)
    out.mkdir(exist_ok=True)
    with TemporaryDirectory() as temp:
        ext = Extractor(Path(temp)/'runtime')
        policy = Policy(ext.rt)
        for task in range(which*5, which*5+5):
            name = names[task]
            geo = cameras[name]['geometry']
            params = train_localizers(ext, task, name, geo, old[str(task)], truths, schedule['folds'])
            params[-1] = val[str(task)]
            records = []
            max_diff = 0.
            selected = [r for r in schedule['windows'] if r['task'] == task]
            with RangeFile(urls[str(task)]['url'], byte_limit=512*1024**2) as stream, h5py.File(stream,'r') as h5:
                for w in selected:
                    f, ep, k = w['frame'], w['episode'], w['fold']
                    demo = h5['data'][w['raw_demo']]
                    state = np.r_[demo['obs/ee_states'][f], demo['obs/gripper_states'][f]].astype(np.float32)
                    np.testing.assert_array_equal(state,w['pose'])
                    future = demo['obs/ee_states'][f+8,:3]
                    np.testing.assert_allclose(future,w['next_hand'],rtol=0,atol=1e-7)
                    delta = (future.astype(float)-state[:3])*100
                    images = [np.ascontiguousarray(demo['obs/'+v][f][::-1,::-1]) for v in ('agentview_rgb','eye_in_hand_rgb')]
                    obs = CurrentObservation(*images,state,name)
                    policy.reset()
                    policy.calls = f//8
                    native = policy.action(obs,7)
                    assert native.shape == (8,7) and np.isfinite(native).all()
                    grids, _ = ext.grids(obs,7+f//8,False)
                    p = params[k]
                    points = np.asarray(p['points'])
                    design, _ = descriptors(grids,state,geo,points)
                    positions = {arm:(predict(design[arm.split('_')[0]],p['prior'],p[arm])@points).tolist()
                                 for arm in ('memory','dino','dino_shuffled')}
                    expert = demo['actions'][f:f+4,:3]
                    if k == -1:
                        for arm in ('native','state_only','dino','dino_shuffled'):
                            act = native if arm=='native' else command(old_policy,arm,task,state,native,positions.get(arm))[0]
                            error = np.abs(act[:4,:3]-expert).mean()
                            max_diff = max(max_diff,abs(error-reference[ep,f,arm]))
                        assert max_diff < 1e-7, (ep,f,max_diff)
                    record = {key:w[key] for key in ('task','episode','frame','split','fold','block','before_contact')}
                    record.update(state=state.tolist(),native=native[:4,:3].flatten().tolist(),
                                  expert=expert.flatten().tolist(),delta=delta.tolist(),positions=positions)
                    records.append(record)
            ext.verify()
            path = out/f'task_{task}.json'
            with path.open('x') as f:
                json.dump(records,f)
            proof = dict(job=job, task=task, count=len(records), max_old_diff=max_diff, sha256=sha(path),
                         schedule=sha(HERE/'clean_schedule.json'), localizer=sha(valfile), source=sha(source),
                         code=sha(__file__), read_bytes=stream.downloaded)
            (out/f'receipt_{task}.json').write_text(json.dumps(proof,indent=2))
            print(proof,flush=True)

if __name__ == '__main__':
    main(int(sys.argv[1]))
