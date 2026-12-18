"""Measure raw-to-rendered context score transfer at the same original clean states."""

from argparse import ArgumentParser
from pathlib import Path
import os
import sys

import numpy as np
from PIL import Image

from research_week_20261204.camera_geometry_gate.qualify import ALIGN, read, sha, write
from research_week_20261204.clean_appearance_router.appearance import block_distances

from .fit import HERE, METHODS, PLAN, appearance, pack


def score_parts(image, weights):
    numbers = appearance(image)
    return [block_distances(block[weights['patches']].ravel(), ref, scale) / normalizer
            for block,(ref,scale,normalizer) in zip(numbers,weights['blocks'],strict=True)]


def audit(fit_job):
    import h5py
    from bind_egl_cuda import bind_egl_to_current_cuda
    from research_week_20261204.grasp_offset_transfer.visual_fit import setup, sha_frame
    from research_week_20261204.release_orientation.measure import make_pose
    from research_week_20261204.scene_visual.validate import RangeFile, labels

    allocation = setup()
    output = HERE / f"render_audit_GPU_{allocation['JobId']}"
    output.mkdir()
    bind_egl_to_current_cuda(output)
    vendor = labels.probe.mine.VENDOR
    sys.path.insert(0,str(vendor))
    os.environ['LIBERO_CONFIG_PATH'] = str(ALIGN.parent / 'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import OffScreenRenderEnv

    plan = read(PLAN)
    path = HERE / f'GPU_{fit_job}'
    receipt = read(path / 'verified.json')
    assert receipt['lock'] == sha(PLAN) and receipt['plus_training_inputs'] == 0
    assert receipt['weights'] == sha(path / 'weights.json') and receipt['frame_hashes'] == sha(path / 'frame_hashes.json')
    model, hashes = read(path / 'weights.json'), read(path / 'frame_hashes.json')['validation']
    specs = labels.checked()['tasks']
    rows = []
    for task in range(10):
        data = specs[str(task)]
        assert 'libero_10' in data['url'].lower() and 'libero-plus' not in data['url'].lower()
        weights = {m:pack(model['models'][m][str(task)]) for m in METHODS}
        env = OffScreenRenderEnv(bddl_file_name=data['bddl'], camera_heights=128, camera_widths=128)
        env.seed(7)
        env.reset()
        try:
            with RangeFile(data['url'], byte_limit=256*1024**2) as stream, h5py.File(stream,'r') as database:
                for case in data['records']:
                    episode = str(case['episode'])
                    if episode not in hashes:
                        continue
                    assert case['split']=='validation' and plan['records'][episode]['task']==task
                    assert case['raw_demo']==plan['records'][episode]['raw_demo']
                    demo=database['data'][case['raw_demo']]
                    pose = np.r_[demo['obs/ee_states'][0], demo['obs/gripper_states'][0]]
                    raw = np.ascontiguousarray(demo['obs/agentview_rgb'][0][::-1,::-1])
                    assert sha_frame(raw,pose)==hashes[episode]
                    xml = demo.attrs['model_file']
                    xml = xml.decode() if isinstance(xml,bytes) else xml
                    env.reset_from_xml_string(labels.probe.relocated(xml,vendor/'libero/libero'))
                    observed = env.set_init_state(demo['states'][1])
                    reconstructed_pose=make_pose(observed)
                    assert labels.qualified(reconstructed_pose,pose,data['limits']), episode
                    native128=env.sim.render(128,128,camera_name='agentview',depth=False)
                    native256=env.sim.render(256,256,camera_name='agentview',depth=False)
                    if np.array_equal(observed['agentview_image'],native128):
                        conv=1
                    else:
                        assert np.array_equal(observed['agentview_image'],native128[::-1])
                        conv=-1
                    variants=dict(released=raw,
                                  rerender128=np.ascontiguousarray(native128[::conv][::-1,::-1]),
                                  rerender256=np.ascontiguousarray(native256[::conv][::-1,::-1]))
                    results={key:{m:score_parts(image,weights[m]) for m in METHODS} for key,image in variants.items()}
                    reference=np.asarray(Image.fromarray(raw).resize((128,128), Image.Resampling.BOX)).astype(float)
                    deltas={key:float(np.abs(np.asarray(Image.fromarray(im).resize((128,128),Image.Resampling.BOX))-reference).mean())
                            for key,im in variants.items()}
                    rows.append(dict(episode=int(episode),task=task,pose_max_abs=float(np.max(np.abs(reconstructed_pose-pose))),
                                     score_parts=results, mean_rgb_delta_pixels=deltas))
        finally:
            env.close()
        print('Original clean validation task',task,'measured',sum(r['task']==task for r in rows),flush=True)
    assert len(rows)==len({r['episode'] for r in rows})==70
    subsets={}
    for key in rows[0]['score_parts']:
        subsets[key]={m:dict(flagged=sum(max(r['score_parts'][key][m])>model['thresholds'][m] for r in rows),
                             median_score=float(np.median([max(r['score_parts'][key][m]) for r in rows])),
                             median_parts=np.median([r['score_parts'][key][m] for r in rows],axis=0).tolist()) for m in METHODS}
    assert all(subsets['released'][m]['flagged']==receipt['flagged'][m] for m in METHODS)
    write(output/'verified.json',dict(model=sha(path/'weights.json'),thresholds=model['thresholds'],
          paired_original_validation_episodes=70,summary=subsets,rows=rows,plus_training_inputs=0,
          new_fit_examples=0,policy_rollouts=0))
    print(subsets,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('fit_job',type=int)
    audit(cli.parse_args().fit_job)
