"""Fit clean pre-release visual likelihood and compare to an existing fixed readout."""

from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from v33.common import sha, write
from research_week_20261204.grasp_handoff.model import read
from research_week_20261204.scene_visual.validate import RangeFile, labels
from research_week_20261204.grasp_offset_transfer.visual_fit import (
    Vision, fit_examples, load_calibration, score_parameters, setup, sha_frame,
)
from research_week_20261204.placement_settle import readout as previous
from .measure import HERE, W


def collect(vision, out):
    source=W/'placement_settle/late_labels_7574534'
    proof=read(source/'verified.json')
    specs=labels.checked()['tasks']
    examples=defaultdict(list)
    images={}
    seen=set()
    for t in range(10):
        f=source/f'task_{t}/labels.json'
        assert sha(f)==proof['assets'][str(f)]
        original=read(f)
        by={}
        for row in original['rows']:
            by.setdefault(row['episode'],[]).append(row)
        if not by:
            continue
        config=specs[str(t)]
        records={r['episode']:r for r in config['records']}
        with RangeFile(config['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
            for episode,rows in sorted(by.items()):
                assert episode in original['trained_ids'] and records[episode]['split']=='train'
                assert episode not in seen
                seen.add(episode)
                demo=db['data'][records[episode]['raw_demo']]
                grids={}
                for row in rows:
                    assert row['source_raw']==records[episode]['raw_demo']
                    frame=row['frame']
                    if frame not in grids:
                        pose=np.r_[demo['obs/ee_states'][frame],demo['obs/gripper_states'][frame]]
                        imgs=[np.ascontiguousarray(demo[f'obs/{cam}'][frame][::-1,::-1])
                              for cam in ('agentview_rgb','eye_in_hand_rgb')]
                        grid=vision.grid(imgs)
                        grids[frame]=pose,grid
                        images[f'{episode}/{frame}']=sha_frame(np.stack(imgs),pose)
                    pose,grid=grids[frame]
                    name=row['goal'][1]
                    local=np.asarray(row['local'])
                    examples[f'{t}/{name}'].append((episode,pose,grid,local))
        print('late train',t,len(by),len(original['rows']),flush=True)
    n=sum(len(v) for v in examples.values())
    assert n==proof['samples']==799
    write(out/'clean_frame_hashes.json',dict(images=images,episodes=sorted(seen),source=sha(source/'verified.json')))
    return examples,seen,n


def run():
    alloc=setup()
    out=HERE/f'late_visual_{alloc["JobId"]}'
    out.mkdir()
    oracle=HERE/'mug_translation_7576160/verified.json'
    assert read(oracle)['counts']==dict(base=0,nominal=0,oracle3d=4)
    vision=Vision()
    examples,seen,n=collect(vision,out)
    model=fit_examples(examples,load_calibration())
    write(out/'models.json',model)

    def both(early,group,grid,pose,cal,donor):
        a,visible=score_parameters(early,group,grid,pose,cal,donor)
        if group not in model['groups']:
            return a,visible
        b,_=score_parameters(model,group,grid,pose,cal,donor)
        a.update(late=b['dino'],late_shuffled=b['shuffled'],late_prior=b['prior'],late_proprio=b['proprio'])
        return a,visible

    with patch.object(previous,'Vision',return_value=vision), patch.object(previous,'score_parameters',both):
        previous.run()
    new=W/f'placement_settle/readout_{alloc["JobId"]}/verified.json'
    first=W/'placement_settle/readout_7574477/verified.json'
    old=read(first)
    evidence=read(new)
    original_held={(r['event'],r['arm']):r for r in old['records'] if r['bilateral']}
    measured={(r['event'],r['arm']):r for r in evidence['records'] if r['bilateral']}
    assert original_held.keys()<=measured.keys()
    for k,v in original_held.items():
        a=measured[k]
        np.testing.assert_allclose(a['truth_correction_cm'],v['truth_correction_cm'],rtol=0,atol=1e-6)
        np.testing.assert_allclose(a['estimated_correction_cm'],v['estimated_correction_cm'],rtol=0,atol=1e-3)
    anchors=sorted({r['event'] for r in original_held.values()})
    scores={}
    for a in ('donor','dino','late','late_prior','late_proprio','late_shuffled'):
        x=[measured[e,a]['error_cm'] for e in anchors]
        scores[a]=dict(mean_cm=float(np.mean(x)),errors=x)
    assert len(anchors)==10
    who=[e for e in anchors if measured[e,'late']['error_cm']<measured[e,'donor']['error_cm']]
    success=scores['late']['mean_cm']+.20<=scores['donor']['mean_cm'] and len(who)>=6
    write(out/'verified.json',dict(train_samples=n,train_episodes=len(seen),held_events=anchors,
         scores=scores,better_than_donor=who,eligible=success,plus_inputs=0,new_policy_rollouts=0,
         evidence={str(p):sha(p) for p in (first,new,oracle,out/'models.json',out/'clean_frame_hashes.json',
                                          Path(__file__),HERE/'late_visual_protocol.md')}))
    print(scores,who,success,flush=True)


if __name__=='__main__':
    run()
