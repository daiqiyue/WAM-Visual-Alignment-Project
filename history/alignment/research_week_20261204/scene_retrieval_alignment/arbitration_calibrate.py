"""Freeze per-task action discrepancy thresholds using only original clean episodes."""

from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from PIL import Image
import torch

from research_week_20261204.scene_visual.fit import (
    CurrentObservation, Extractor, RangeFile, live_allocation, teacher_grid,
)
from research_week_20261204.scene_visual.commands import commands
from research_week_20261204.scene_visual.validate import load
from research_week_20261204.scene_registered_demo.run import choose, displacement
from .full_panel import HERE, W, ALIGN, read, sha, write
from .rank import posterior


def packet_stats(native, script, expert):
    assert native.shape == script.shape == expert.shape == (8,7)
    assert all(np.isfinite(x).all() for x in (native,script,expert))
    xyz = slice(0,3)
    return dict(discrepancy=float(np.abs(native[:,xyz]-script[:,xyz]).mean()),
                native_expert_error=float(np.abs(native[:,xyz]-expert[:,xyz]).mean()),
                retrieval_expert_error=float(np.abs(script[:,xyz]-expert[:,xyz]).mean()))


def task_rows(task, ext, task_spec, dino, camera, instruction):
    split, bank = load(task)
    train, val = set(split['train_ids']), set(split['val_ids'])
    assert train.isdisjoint(val)
    rows = []
    with RangeFile(task_spec['url'],byte_limit=384*1024**2) as stream, h5py.File(stream,'r') as db:
        for example in task_spec['samples']:
            episode = example['episode']
            category = 'train' if episode in train else 'validation'
            assert episode in train | val and example['split']==category
            record = db['data'][example['raw_demo']]
            images = [np.ascontiguousarray(record['obs/'+name][0][::-1,::-1])
                      for name in ('agentview_rgb','eye_in_hand_rgb')]
            proprio = np.r_[record['obs/ee_states'][0],record['obs/gripper_states'][0]].astype(np.float32)
            native = ext.rt.predict_action(CurrentObservation(*images,proprio,instruction),7)
            small = [np.asarray(Image.fromarray(x).resize((128,128),Image.Resampling.BOX)) for x in images]
            obs = CurrentObservation(*small,proprio,instruction)
            grid = (teacher_grid(ext.teacher,obs,ext.dino_proj)@ext.dino_out).reshape(2,14,14,32).cpu().numpy()
            layout, _ = posterior(grid,proprio,camera,dino)
            hand = proprio.astype(float)
            donor = choose([b for b in bank if b['e']!=episode],hand,layout)
            assert donor['e'] in train and donor['e']!=episode
            ref = donor['pose'][:,:3]
            shift = displacement(ref,np.vstack([ref[0],donor['points']]),np.vstack([hand[:3],layout]))
            proposal = commands(donor,shift,hand,0)
            expert = record['actions'][1:9]
            rows.append(dict(task=task, episode=episode, split=category, donor=donor['e'],
                             **packet_stats(native, proposal, expert)))
    assert len(rows)==len(train)+len(val)
    return rows


@torch.no_grad()
def main():
    job = live_allocation()
    out = HERE/f"arbitration_calibration_{job['JobId']}"
    out.mkdir()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan_file = ALIGN/'v320_contact_lead_visual_probe/plan.json'
    camera_file = ALIGN/'v142_projected_grasp/completed.json'
    instruction_file = W/'motion_direct/clean_motion_weights.json'
    model_file = W/'scene_visual/GPU_7557977/models.json'
    assert sha(model_file)==read(model_file.with_name('verified.json'))['assets'][str(model_file)]
    instructions = {v:k for k,v in read(instruction_file)['instruction_map'].items()}
    plans = read(plan_file)['tasks']
    cameras = read(camera_file)['camera_calibration']
    dino = read(model_file)
    report, records = {}, []
    with TemporaryDirectory() as tmp:
        ext = Extractor(Path(tmp)/'rt')
        assert ext.point['receipt']['sha256']==read(W/'motion_direct/lock.json')['checkpoint_sha256']
        for task in range(10):
            instruction = instructions[task]
            rows = task_rows(task,ext,plans[str(task)],dino[str(task)],cameras[instruction]['geometry'],instruction)
            train = [r for r in rows if r['split']=='train']
            validation = [r for r in rows if r['split']=='validation']
            threshold = float(np.quantile([r['discrepancy'] for r in train],.95,method='higher'))
            flagged = [r['episode'] for r in validation if r['discrepancy']>threshold]
            report[str(task)] = dict(threshold=threshold,train=len(train),validation=len(validation),
                                     flagged=flagged,
                                     validation_native_better=sum(r['native_expert_error']<r['retrieval_expert_error']
                                                                  for r in validation if r['episode'] in flagged))
            records.extend(rows)
            write(out/f'task_{task}.json',dict(rows=rows,rule=report[str(task)]))
            print(task,report[str(task)],flush=True)
        ext.verify()
    assert sum(r['train'] for r in report.values())==308
    assert sum(r['validation'] for r in report.values())==70
    activated = sum(len(r['flagged']) for r in report.values())
    sources = [plan_file,camera_file,instruction_file,model_file,Path(__file__),HERE/'arbitration_protocol.md']
    write(out/'verified.json',dict(tasks=report,rows=records,clean_validation_activations=activated,
                                  eligible=activated<=7,plus_training_inputs=0,policy_rollouts=0,
                                  sources={str(p):sha(p) for p in sources}))


if __name__=='__main__':
    main()
