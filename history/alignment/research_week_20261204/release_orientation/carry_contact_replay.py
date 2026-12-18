"""Check whether the shallow-descent losses coincide with mug-to-plate contact."""

import json
import os
from pathlib import Path
import random
import sys

import h5py
import numpy as np

from simulator_logging import prepare_simulator_logging
from v33.common import ROOT, sha, write
from research_week_20261204.grasp_handoff.model import read
from research_week_20261204.placement_settle.packet_clean import signature
from research_week_20261204.scene_visual.validate import RangeFile, labels
from .measure import HERE, W, make_pose


def contact_names(env):
    model, data = env.sim.model,env.sim.data
    mug = env.env.obj_body_id['porcelain_mug_1']
    plate = env.env.obj_body_id['plate_1']

    def belongs(body,root):
        while body and body!=root:
            body = model.body_parentid[body]
        return body==root

    names = set()
    plate_hit = False
    for c in data.contact[:data.ncon]:
        a,b = map(int,model.geom_bodyid[[c.geom1,c.geom2]])
        if belongs(a,mug):
            other = b
        elif belongs(b,mug):
            other = a
        else:
            continue
        names.add(model.body_id2name(other))
        plate_hit |= belongs(other,plate)
    return sorted(names),bool(plate_hit)


def main(carry,grasp):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    out = HERE/f'carry_contact_replay_{os.environ["SLURM_JOB_ID"]}'
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0,str(labels.probe.mine.VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT/'phase1/configs/libero')
    from libero.libero.envs.env_wrapper import ControlEnv

    d = read(grasp)
    assert all(sha(Path(p))==h for p,h in d['proof'].items())
    cases = [r for r in d['rows'] if r['arm']=='rim_carry' and not r['success'] and not r['held_at_open']]
    assert len(cases)==3 and all(r['task']==1 for r in cases)
    spec = labels.checked()['tasks']['1']
    refs = {r['episode']:r for r in spec['records']}
    actions_file = carry/'task_1/actions.npz'
    proof = carry/'task_1/verified.json'
    assert read(proof)['actions']==sha(actions_file)
    reset = W/'scene_visual/stable_7558264/task_1/reset.jsonl'
    expected = {r['episode']:r for line in reset.read_text().splitlines() if (r:=json.loads(line))['arm']=='dino'}
    rows = []
    with np.load(actions_file) as archive, RangeFile(spec['url'],byte_limit=384*1024**2) as file,h5py.File(file,'r') as db:
        for r in cases:
            e = r['episode']
            assert refs[e]['split']=='validation'
            actions = archive[f'{e}/rim_carry']
            demo = db['data'][refs[e]['raw_demo']]
            first,second = demo['states'][:2]
            warm = demo['actions'][0]
            xml = demo.attrs['model_file']
            if isinstance(xml,bytes):
                xml = xml.decode()
            xml = labels.probe.relocated(xml,labels.probe.mine.VENDOR/'libero/libero')
            random.seed(7)
            np.random.seed(7)
            env = ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
            try:
                env.seed(7)
                env.reset()
                env.reset_from_xml_string(xml)
                env.set_init_state(first)
                env.step(warm.tolist())
                obs = env.set_init_state(second)
                robot = env.robots[0]
                robot.controller.update(force=True)
                state = env.sim.data
                hashes = list(map(signature,(env.sim.get_state().flatten(),state.ctrl,state.qacc_warmstart,make_pose(obs),
                                             robot.controller.goal_pos,robot.controller.goal_ori,robot.gripper.current_action)))
                assert hashes==expected[e]['start_hashes']
                samples = []
                for k in range(len(actions)+1):
                    if r['first_stable']<=k<=r['opening']:
                        bodies,plate_hit = contact_names(env)
                        samples.append(dict(step=k,other_bodies=bodies,plate=plate_hit))
                    if k<len(actions):
                        _,_,done,_ = env.step(actions[k].tolist())
                        if k<len(actions)-1:
                            assert not done and not env.check_success()
                assert int(env.check_success())==r['success']
            finally:
                env.close()
            plate = [v['step'] for v in samples if v['plate']]
            rows.append(dict(episode=e,last_bilateral=r['last_bilateral'],opening=r['opening'],plate_contact_steps=plate,
                             samples=samples))
            print(e,'last bilateral',r['last_bilateral'],'first plate contact',min(plate,default=None),flush=True)
    write(out/'verified.json',dict(rows=rows,plus_inputs=0,new_policy_rollouts=0,
            proof={str(p):sha(p) for p in (grasp,actions_file,proof,reset,Path(__file__))}))


if __name__=='__main__':
    main(*(Path(x).absolute() for x in sys.argv[1:]))
