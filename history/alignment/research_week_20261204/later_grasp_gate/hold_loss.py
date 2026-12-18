"""Calibrate a causal loss-of-grasp alarm exclusively from clean executions."""

import os
from pathlib import Path

import numpy as np

from ..acquisition_release import detector
from ..camera_geometry_gate.qualify import ALIGN, read, sha, write
from ..first_grasp_gate.fit import DETECTOR, POSES
from ..first_grasp_gate.monitor import PACKET
from ..layout_support_diagnostic.closure_timing import read_bank
from ..residual_goal_readout import extract, recover
from .calibrate import HERE


MIN_DROP_M = .002
MIN_EPISODES = 10
MIN_VALIDATION = 5


def alarms(commands, observations, model):
    """Measure lasting closure-width drops after two acquisition-consistent packets."""
    commands, observed = np.asarray(commands), np.asarray(observations)
    assert observed.ndim == 2 and observed.shape[1] == 8
    assert np.isfinite(observed).all() and np.all(np.isin(commands, (-1,1)))
    closed, threshold = commands>0, model['settings']['observed']
    best, last_width, last_acquired = None, None, False
    candidates = []
    for i in range(1,min(len(observed),len(closed)//PACKET+1)):
        tick = i*PACKET
        if not closed[tick-PACKET:tick].all():
            best,last_width,last_acquired = None,None,False
            continue
        width = float(observed[i,6]-observed[i,7])
        p = detector.probability(model,detector.features(observed[max(0,i-3):i+1]))
        acquired = p >= threshold
        if last_width is not None:
            if best is not None:
                candidates.append(dict(tick=tick,drop_m=max(0.,best-max(width,last_width)),
                                       reference_m=best, aperture_m=width))
            if acquired and last_acquired and abs(width-last_width) <= MIN_DROP_M:
                pair = min(width,last_width)
                best = pair if best is None else max(best,pair)
        last_width,last_acquired = width,acquired
    return candidates


def clean_examples():
    from hashlib import sha256
    import h5py

    plan = extract.locked()
    assert plan['episodes'] == [308,70] and plan['plus_training_inputs'] == 0
    bank,_,evidence = read_bank()
    sources = {str(p):h for p,h in evidence.items()}
    recover.WIDTH = 512*1024
    for task in range(10):
        archive = POSES/f'task_{task}.json'
        digest = sha(archive)
        assert digest == read(POSES/f'receipt_{task}.json')['sha256']
        sources[str(archive)] = digest
        poses = {r['episode']:r for r in read(archive)}
        missing = []
        spec = plan['tasks'][str(task)]
        for r in spec['records']:
            previous = poses[r['episode']]
            assert previous['split'] == r['split'] and previous['raw_demo'] == r['raw_demo']
            source = ALIGN.parent/r['source_input']
            assert sha(source) == r['source_input_sha256']
            sources[str(source)] = r['source_input_sha256']
            with np.load(source,allow_pickle=False) as stored:
                frames, commands = stored['raw_frames'],stored['expert_actions'][:,6]
            if r['split'] == 'train':
                dense = bank[task][r['episode']]
                assert len(dense) == previous['steps']-1
                np.testing.assert_array_equal(dense[frames[frames>0]-1],commands[frames>0])
            elif np.array_equal(frames,np.arange(previous['steps'])):
                dense = commands[1:]
            else:
                missing.append((r,previous,frames,commands))
                continue
            yield task,r,dense,previous['observations'],sources,False
        if missing:
            with recover.RecoverableRange(spec['url'],byte_limit=128*1024**2) as stream, h5py.File(stream,'r') as dataset:
                for r,previous,frames,commands in missing:
                    exact = dataset['data'][r['raw_demo']]['actions'][:,6]
                    assert len(exact) == previous['steps']
                    np.testing.assert_array_equal(exact[frames],commands)
                    digest = sha256(np.ascontiguousarray(exact).tobytes()).hexdigest()
                    yield task,r,exact[1:],previous['observations'],sources,digest


def main():
    sources = {}
    model = read(DETECTOR)
    assert all(sha(Path(p)) == h for p,h in model['sources'].items())
    rows = []
    for task,r,commands,history,sources,recovered in clean_examples():
        found = alarms(commands,history,model)
        rows.append(dict(task=task,episode=r['episode'],split=r['split'],eligible_packets=len(found),
                         max_drop_m=max((item['drop_m'] for item in found),default=None),
                         packets=found,recovered_clean_actions_sha256=recovered))
    assert len({r['episode'] for r in rows}) == 378
    assert sum(r['split']=='train' for r in rows) == 308 and sum(r['split']=='validation' for r in rows) == 70
    per_task = {}
    for t in range(10):
        learn = [r['max_drop_m'] for r in rows if r['task']==t and r['split']=='train' and r['eligible_packets']]
        val = [r for r in rows if r['task']==t and r['split']=='validation' and r['eligible_packets']]
        usable = len(learn)>=MIN_EPISODES
        limit = max(MIN_DROP_M,float(np.quantile(learn,.99,method='higher'))) if usable else None
        interruptions = [r['episode'] for r in val if limit is not None and r['max_drop_m']>limit]
        per_task[t] = dict(train=len(learn),validation=len(val),threshold_m=limit,
                           false_interruptions=interruptions,
                           qualified=usable and len(val)>=MIN_VALIDATION and not interruptions)
    out = HERE/f"hold_loss_CPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    supplied = (Path(__file__),DETECTOR,extract.LOCK,HERE/'hold_loss_protocol.md',HERE/'HOLD_LOSS.sbatch')
    sources.update({str(p):sha(p) for p in supplied})
    write(out/'verified.json',dict(sources=sources,per_task=per_task,rows=rows,
          train_episodes=308,validation_episodes=70,plus_training_inputs=0,new_policy_scores=0))
    print('Clean hold-loss calibration',per_task,flush=True)


if __name__ == '__main__':
    main()
