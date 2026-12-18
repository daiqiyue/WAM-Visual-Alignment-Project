"""Audit late second-pot placement in the original clean episode states."""

import os
from pathlib import Path
import sys

import h5py
import numpy as np

from v33.common import ROOT, sha, write
from v265_clean_fixture_stage.mine import VENDOR
from research_week_20261204.scene_visual.validate import RangeFile, Trace, labels, load, prepare_simulator_logging

HERE = Path(__file__).resolve().parent
W = HERE.parent
TASK = 6


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    out = HERE/f"moka_terminal_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    prepare_simulator_logging(out)
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(VENDOR))
    from libero.libero.envs.env_wrapper import ControlEnv
    from robosuite.utils.transform_utils import quat2axisangle

    split, source = load(TASK)
    bank = {r['e']:r for r in source}
    train, val = set(split['train_ids']), set(split['val_ids'])
    assert not train & val and set(bank) == train
    spec = labels.checked()['tasks'][str(TASK)]
    old_path = W/'release_verification/recovery_7559921/task_6/records.json'
    env = ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7)
    env.reset()
    rows = []
    try:
        with RangeFile(spec['url'],byte_limit=384*1024**2) as stream,h5py.File(stream,'r') as db:
            for record in spec['records']:
                e = record['episode']
                if e not in train | val:
                    continue
                assert record['split'] == ('train' if e in train else 'validation')
                raw = db['data'][record['raw_demo']]
                actions = raw['actions'][:]
                assert len(actions) == len(raw['states'])
                old = ROOT/record['source_input']
                assert sha(old) == record['source_input_sha256']
                with np.load(old) as matched:
                    np.testing.assert_array_equal(actions[matched['raw_frames']],matched['expert_actions'])
                if e in train:
                    np.testing.assert_array_equal(actions[1:],bank[e]['cmd'])
                grips = actions[:,6]
                change = np.flatnonzero((grips[:-1]>0)&(grips[1:]<0))+1
                open_start = [int(k) for k in change if k>=4 and k+4<=len(actions)
                              and (grips[k-4:k]>0).all() and (grips[k:k+4]<0).all()]
                xml = raw.attrs['model_file']
                if isinstance(xml,bytes):
                    xml = xml.decode()
                env.reset_from_xml_string(labels.probe.relocated(xml,VENDOR/'libero/libero'))
                trace = Trace(env)
                pot_goals={g[1]:i for i,g in enumerate(trace.goals) if g[0].lower()=='on' and g[1].startswith('moka_pot')}
                assert set(pot_goals)=={'moka_pot_1','moka_pot_2'}
                small = {j for k in open_start for j in range(k-4,min(k+17,len(actions)))}
                selected = sorted(small | set(range(max(0,len(actions)-8),len(actions))))
                for f in selected:
                    obs=env.set_init_state(raw['states'][f])
                    if f>0 and e in train:
                        p=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),
                                obs['robot0_gripper_qpos']]
                        assert labels.qualified(p,bank[e]['pose'][f-1],spec['limits'])
                    trace.record(env,None)
                observed=dict(zip(selected,trace.samples,strict=True))
                events=[]
                final=observed[len(actions)-1]
                for k in open_start:
                    for subject,goal in pot_goals.items():
                        idx=trace.names.index(trace.subject_bodies[subject])
                        if sum(observed[f][1][idx]==3 for f in range(k-3,k))<2:
                            continue
                        tail=[(j,bool(observed[j][-1][goal])) for j in selected if k <= j <= k+16]
                        events.append(dict(subject=subject,release=k,steps_available=len(actions)-1-k,
                                           first_placed=next((f for f,v in tail if v),None),
                                           terminal_placed=bool(final[-1][goal]),placed_window=tail))
                rows.append(dict(episode=e,split=record['split'],frames=len(actions),events=events,
                                 goals=trace.goals,terminal=[bool(v) for v in final[-1]]))
                print(e,[(r['subject'],r['steps_available'],r['terminal_placed']) for r in events],flush=True)
    finally:
        env.close()
    assert {r['episode'] for r in rows} == train|val and len(rows)==len(train|val)
    write(out/'verified.json',dict(rows=rows,train=sorted(train),validation=sorted(val),
                                    earlier_censored_source=sha(old_path), no_new_policy_rollouts=True,
                                    no_plus_frames=True, code=sha(__file__)))


if __name__ == '__main__':
    run()
