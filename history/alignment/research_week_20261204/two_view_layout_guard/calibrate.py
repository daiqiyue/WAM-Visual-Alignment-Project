"""Calibrate both geometry scores on original clean physical starts."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from research_week_20261204.camera_geometry_gate.qualify import ALIGN, read, sha, write
from research_week_20261204.static_context_routing.matched_render import fit as context

from . import score


HERE = Path(__file__).resolve().parent
PLAN = HERE/'execution.json'
MODELS = HERE.parent/'scene_visual/GPU_7557977/models.json'
CAMERAS = ALIGN/'v142_projected_grasp/completed.json'
DATA = ALIGN/'v318_original_grasp_events/plan.json'
SPLIT = ALIGN.parent/'dataset_split_v3.json'
ENCODER = ALIGN/'assets/facebook/dinov2-with-registers-base'
QUANTILE = .99


def freeze():
    fit = read(MODELS.parent/'verified.json')
    assert fit['train']==context.COUNTS['train'] and fit['val']==context.COUNTS['validation']
    assert fit['assets'][str(MODELS)]==sha(MODELS)
    old = read(context.PLAN)
    assert old['counts']==context.COUNTS and old['plus_training_inputs']==0
    sources = [Path(__file__),Path(score.__file__),HERE/'protocol.md',HERE/'CALIBRATE.sbatch',
               MODELS,MODELS.parent/'verified.json',CAMERAS,DATA,SPLIT,context.PLAN,context.old.PLAN,
               context.SOURCE/'frame_hashes.json',context.LIVE,ENCODER/'config.json',
               ENCODER/'model.safetensors',ALIGN/'expanded_plus/environment.py',
               ALIGN/'v315_raw_camera_probe_recovery/extract.py',
               HERE.parent/'local_grasp_likelihood/geometry.py',HERE.parent/'grasp_offset_transfer/visual_fit.py']
    write(PLAN,dict(sources={str(p):sha(p) for p in sources},clean_counts=context.COUNTS,
                    plus_training_inputs=0,seed=7,pixels=256,threshold_quantile=QUANTILE,
                    development=sha(context.LIVE),methods=list(score.METHODS)))
    print('Frozen clean calibration',sha(PLAN),flush=True)


def encode(vision, images):
    pair = [np.asarray(Image.fromarray(im).resize((128,128),Image.Resampling.BOX)) for im in images]
    return vision.grid(pair)


def collect(phase, plan, hashes, vision, models, instructions, cameras):
    import h5py
    from expanded_plus.environment import current_observation, hash_array
    from libero.libero.envs.env_wrapper import OffScreenRenderEnv
    from research_week_20261204.grasp_offset_transfer.visual_fit import sha_frame
    from research_week_20261204.release_orientation.measure import make_pose
    from research_week_20261204.scene_visual.validate import RangeFile, labels

    specs = labels.checked()['tasks']
    vendor = labels.probe.mine.VENDOR/'libero/libero'
    locked = read(context.old.PLAN)['records']
    results, seen = [], set()
    for task in range(10):
        spec = specs[str(task)]
        assert 'libero_10' in spec['url'].lower() and 'libero-plus' not in spec['url'].lower()
        pixels = plan['pixels']
        env = OffScreenRenderEnv(bddl_file_name=spec['bddl'],camera_heights=pixels,camera_widths=pixels)
        env.seed(plan['seed'])
        env.reset()
        count = 0
        try:
            with RangeFile(spec['url'],byte_limit=512*1024**2) as stream, h5py.File(stream,'r') as database:
                for row in spec['records']:
                    episode = str(row['episode'])
                    if episode not in hashes:
                        continue
                    contract = locked[episode]
                    assert episode not in seen and row['split']==contract['split']==phase
                    assert contract['task']==task and row['raw_demo']==contract['raw_demo']
                    demo = database['data'][row['raw_demo']]
                    stored = np.r_[demo['obs/ee_states'][0],demo['obs/gripper_states'][0]]
                    source = np.ascontiguousarray(demo['obs/agentview_rgb'][0][::-1,::-1])
                    assert sha_frame(source,stored)==hashes[episode]
                    xml = demo.attrs['model_file']
                    xml = xml.decode() if isinstance(xml,bytes) else xml
                    env.reset_from_xml_string(labels.probe.relocated(xml,vendor))
                    observed = env.set_init_state(demo['states'][1])
                    assert labels.qualified(make_pose(observed),stored,spec['limits']),episode
                    external, wrist, pose = current_observation(observed)
                    assert external.max()>external.min() and wrist.max()>wrist.min(),episode
                    grid = encode(vision,(external,wrist))
                    measured = score.score(grid,pose,cameras[instructions[task]]['geometry'],models[str(task)])
                    results.append(dict(episode=int(episode),task=task,split=phase,source=hashes[episode],
                                        rendered=[hash_array(external),hash_array(wrist)],measured=measured))
                    seen.add(episode)
                    count +=1
                    if count==1:
                        print(phase,'task',task,'verified first observation',episode,flush=True)
        finally:
            env.close()
        print(phase,'task',task,'observations',count,flush=True)
    assert seen==set(hashes) and len(results)==plan['clean_counts'][phase]
    return results


def calibrate():
    from bind_egl_cuda import bind_egl_to_current_cuda
    from research_week_20261204.grasp_offset_transfer.visual_fit import Vision, setup
    from research_week_20261204.scene_visual.validate import labels

    plan = read(PLAN)
    assert plan['clean_counts']==context.COUNTS and plan['plus_training_inputs']==0
    assert all(sha(Path(k))==v for k,v in plan['sources'].items())
    allocation = setup()
    output = HERE/f"GPU_{allocation['JobId']}"
    output.mkdir()
    bind_egl_to_current_cuda(output)
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(ALIGN.parent/'phase1/configs/libero')
    models, cameras = read(MODELS), read(CAMERAS)['camera_calibration']
    instructions = {e['task_index']:e['instruction'] for e in read(SPLIT)['episodes'] if e['split']=='train'}
    hashes = read(context.SOURCE/'frame_hashes.json')
    vision = Vision()
    train = collect('train',plan,hashes['train'],vision,models,instructions,cameras)
    reference = {m:[r['measured'][m]['score'] for r in train if r['measured'][m] is not None] for m in score.METHODS}
    thresholds = {m:max(0.,float(np.quantile(v,plan['threshold_quantile'],method='higher'))) if v else None
                  for m,v in reference.items()}
    checkpoint = output/'thresholds.json'
    write(checkpoint,dict(lock=sha(PLAN),models=sha(MODELS),thresholds=thresholds,
                          training_available={m:len(v) for m,v in reference.items()},plus_training_inputs=0))
    validation = collect('validation',plan,hashes['validation'],vision,models,instructions,cameras)
    assert {r['episode'] for r in train}.isdisjoint(r['episode'] for r in validation)
    measurements = output/'observations.json'
    write(measurements,dict(train=train,validation=validation))
    results = {}
    for phase, rows in (('train',train),('validation',validation)):
        results[phase]={}
        for m in score.METHODS:
            eligible=[r['measured'][m]['score'] for r in rows if r['measured'][m] is not None]
            results[phase][m]=dict(eligible=len(eligible),flagged=sum(s>thresholds[m] for s in eligible) if thresholds[m] is not None else 0)
    write(output/'verified.json',dict(lock=sha(PLAN),thresholds=sha(checkpoint),observations=sha(measurements),
                                      clean_counts=plan['clean_counts'],results=results,plus_training_inputs=0,
                                      optimizer_updates=0,new_policy_rollouts=0))
    print(results,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','calibrate'))
    {'freeze':freeze,'calibrate':calibrate}[parser.parse_args().mode]()
