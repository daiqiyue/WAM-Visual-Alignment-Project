"""Collect only previously unexecuted transfers for the fixed clean proposal union."""

import json
import os
from pathlib import Path
import random
import sys

import h5py
import numpy as np

from research_week_20261204.clean_transfer_rank.features import candidates, prepare
from research_week_20261204.scene_registered_demo.run import choose
from research_week_20261204.scene_retrieval_alignment.full_panel import read, sha, write
from research_week_20261204.scene_visual.validate import RangeFile, labels, load, prepare_simulator_logging
from research_week_20261204.transport_warp.control import load_annotations
from research_week_20261204.transport_warp.validate import BASE, VISION, digest, replay

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/'clean_transfer_rank'


def collect(task, split_name, out, smoke_count=None):
    assert split_name in ('train','validation') and os.environ['CUDA_VISIBLE_DEVICES']==''
    dest = out/f'task_{task}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(labels.ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    def wrist(obs):
        return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]

    split, bank = load(task)
    donors = {b['e']:b for b in bank}
    all_points = np.stack([b['points'] for b in bank])
    population = all_points.mean(axis=0)
    ids = split['train_ids'] if split_name=='train' else split['val_ids']
    assert set(ids).isdisjoint(split['val_ids'] if split_name=='train' else donors)
    if smoke_count is not None:
        ids = ids[:smoke_count]
    spec = labels.checked()['tasks'][str(task)]
    records = {r['episode']:r for r in spec['records']}
    transfer = PREVIOUS/'labels_7579452'/f'task_{task}'
    former_train = read(transfer/'verified.json')
    annotations, sources = load_annotations(task)
    sources[str(transfer/'verified.json')] = sha(transfer/'verified.json')
    assert set(former_train['train'])==set(donors) and not former_train['plus_training_inputs']
    if split_name=='validation':
        proposal = VISION/'validation_predictions.json'
        archive = BASE/f'task_{task}/reset.jsonl'
        previous = PREVIOUS/'fit_7579468'/f'task_{task}/verified.json'
        prior = read(previous)
        assert read(PREVIOUS/'fit_7579468/verified.json')['weights']==prior['weights']
        assert sha(proposal)==read(VISION/'verified.json')['assets'][str(proposal)]
        predictions = read(proposal)
        reference = {r['episode']:r for l in archive.read_text().splitlines() if (r:=json.loads(l))['arm']=='dino'}
        action_file, = (Path(p) for p in prior['assets'])
        assert sha(action_file)==prior['assets'][str(action_file)]
        old_val = {(r['episode'],r['donor']):r for r in prior['rows']}
        with np.load(action_file,allow_pickle=False) as actions:
            for (e,d),r in old_val.items():
                if r['executed']:
                    assert r['actions']==digest(actions[f'{e}/{d}'])
                else:
                    old = reference[e]
                    assert (d,r['success'],r['steps'],r['actions'])==(old['source'],old['success'],old['executed'],old['commands'])
        sources.update({str(p):sha(p) for p in (proposal,archive,previous,action_file)})

    def restore(entry):
        state0,state1,warm,xml = entry
        random.seed(7)
        np.random.seed(7)
        env = ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
        try:
            env.seed(7)
            env.reset()
            env.reset_from_xml_string(xml)
            env.set_init_state(state0)
            env.step(warm.tolist())
            obs = env.set_init_state(state1)
            start = wrist(obs)
            robot = env.robots[0]
            robot.controller.update(force=True)
            d = env.sim.data
            sig = list(map(digest,(env.sim.get_state().flatten(),d.ctrl,d.qacc_warmstart,start,
                                   robot.controller.goal_pos,robot.controller.goal_ori,robot.gripper.current_action)))
        except BaseException:
            env.close()
            raise
        return env,obs,start,sig

    results = []
    traces = {}
    with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
        for e in ids:
            record = records[e]
            assert record['split']==split_name
            g = db['data'][record['raw_demo']]
            xml = g.attrs['model_file']
            xml = labels.probe.relocated(xml.decode() if isinstance(xml,bytes) else xml,labels.probe.mine.VENDOR/'libero/libero')
            s0,s1 = g['states'][:2]
            entry = (s0,s1,g['actions'][0],xml)
            if split_name=='train':
                old = read(transfer/f'episode_{e}.json')
                assert old['original_split']=='train'
                assert old['rows']==[r for r in former_train['rows'] if r['episode']==e]
                previous_by_donor = {r['donor']:r for r in old['rows']}
                expected = old['init_sha256']
                layout = donors[e]['points']
                mean = (len(bank)*population-layout)/(len(bank)-1)
            else:
                previous_by_donor = {donor:r for (eid,donor),r in old_val.items() if eid==e}
                expected = reference[e]['start_hashes']
                assert predictions[str(e)]['task']==task
                layout = np.asarray(predictions[str(e)]['dino'])
                mean = population
            env,obs,start,sig = restore(entry)
            try:
                assert sig==expected
                choices = candidates(bank,e,start,layout)
                mean_donor = choose([b for b in bank if b['e']!=e],start,mean)
                assert len({b['e'] for b in choices})==3
                if split_name=='train':
                    assert [b['e'] for b in choices]==list(previous_by_donor)
                else:
                    assert old_val[(e,choices[0]['e'])]['donor']==choices[0]['e']
                    assert any(r['arm']=='fixed_second' and r['donor']==choices[1]['e'] for r in prior['rows'] if r['episode']==e)
                if mean_donor['e'] not in {b['e'] for b in choices}:
                    choices.append(mean_donor)
                new_trials = 0
                group = []
                for rank,b in enumerate(choices):
                    d = b['e']
                    shift,features = prepare(b,start,layout,annotations.get(d,[]))
                    previous = previous_by_donor.get(d)
                    if previous is not None:
                        if split_name=='train':
                            assert features==previous['features']
                        action_sha = previous.get('action_sha256',previous.get('actions'))
                        success,steps = previous['success'],previous['steps']
                    else:
                        if new_trials:
                            env.close()
                            env,obs,again,sig = restore(entry)
                            assert sig==expected and np.array_equal(again,start)
                        actions,success,_,_ = replay(env,obs,wrist,b,shift,np.zeros_like(shift),'base',[])
                        steps,action_sha = len(actions),digest(actions)
                        new_trials += 1
                        if split_name=='validation':
                            traces[f'{e}/{d}'] = actions
                    group.append(dict(episode=e,donor=d,rank=rank,features=features,success=success,
                                      steps=steps,action_sha256=action_sha,reused=previous is not None))
            finally:
                env.close()
            results.append(dict(episode=e,init_sha256=expected,mean_donor=mean_donor['e'],candidates=group))
            write(dest/f'episode_{e}.json',results[-1])
            print(task,e,'candidates',len(group),'new',new_trials,flush=True)
    assets = {}
    if split_name=='validation':
        path = dest/'actions.npz'
        np.savez_compressed(path,**traces)
        assets[str(path)] = sha(path)
    write(dest/'verified.json',dict(task=task,split=split_name,rows=results,provenance=sources,assets=assets,
                                    protocol=sha(HERE/'protocol.md'),code=sha(Path(__file__)),sampled=smoke_count,
                                    plus_training_inputs=0))


if __name__=='__main__':
    collect(int(sys.argv[1]),sys.argv[2],Path(sys.argv[3]).absolute(),*(int(n) for n in sys.argv[4:]))
