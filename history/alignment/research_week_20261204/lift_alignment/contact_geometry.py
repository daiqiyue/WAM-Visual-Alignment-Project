"""Compare finger contact geometry at the same three-step grasp event."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
from statistics import median
import sys

import numpy as np

from v318_original_grasp_events import labels as clean

from ..background_carry_correction.early_visual import RetryRangeFile
from ..camera_geometry_gate.qualify import ALIGN, read, sha, write
from ..layout_support_diagnostic import closure_timing as timing
from . import probe


HERE = Path(__file__).resolve().parent
PLAN = HERE/'contact_geometry_lock.json'


def freeze():
    timing_plan=read(timing.LOCK)
    probe_plan=read(probe.PLAN)
    confirmation=read(HERE/'probe_readback.json')
    assert confirmation['independent_starts']==8 and confirmation['intervention_pairs']==13
    _, events, sources=timing.read_bank()
    inst=read(timing.INSTRUCTIONS)['instruction_map']
    matched=[]
    for row in probe_plan['rows']:
        selected=timing_plan['cases'][row['case']]
        ref=Path(selected['reference']['receipt'])
        task=inst[read(ref)['first']['instruction']]
        episode=selected['donor']
        original=events[task][episode]
        assert original['split']=='train'
        assert row['target']==selected['target']
        sources[ref]=sha(ref)
        matched.append(dict(case=row['case'], offset=row['offset'], disturbed_event_start=row['insert_after']-2,
                            task=task, episode=episode, clean_raw_demo=original['raw_demo'],
                            clean_event_start=selected['donor_contact'], target=row['target']))
    paths=(Path(__file__), HERE/'CONTACT_GEOMETRY.sbatch', HERE/'probe_readback.json', probe.PLAN, timing.LOCK,
           clean.PLAN, Path(clean.__file__), Path(timing.__file__), timing.INSTRUCTIONS,
           timing.HERE/'closure_timing_CPU_7601260/verified.json', HERE/'contact_geometry_protocol.md')
    sources.update({p:sha(p) for p in paths})
    write(PLAN,dict(sources={str(p):h for p,h in sources.items()},matched=matched,source_scope='Original clean donors and exposed case replays',
                    policy_rollouts=0,plus_training_inputs=0,contacts_per_event=3))


def finger_contacts(world, track, target):
    from v149_background_contact_replay.replay import Trace

    trace=Trace(world)
    column=trace.names.index(trace.subject_bodies[target])
    assert trace.movable[column]
    body=trace.bodies[column]
    geomset=trace.targets[column]
    sides=trace.finger_geoms
    data=world.sim.data
    center=data.body_xpos[body]
    orient=data.body_xmat[body].reshape(3,3)
    result=[[],[]]
    for i in range(data.ncon):
        contact=data.contact[i]
        for side,fingers in enumerate(sides):
            if contact.geom1 in fingers and contact.geom2 in geomset:
                sign,geom=1,contact.geom1
            elif contact.geom2 in fingers and contact.geom1 in geomset:
                sign,geom=-1,contact.geom2
            else:
                continue
            result[side].append(dict(point_m=((contact.pos-center)@orient).tolist(),
                                     normal=((sign*contact.frame[:3])@orient).tolist(),
                                     finger_geom=world.sim.model.geom_id2name(geom)))
    assert all(result), (target,track,result)
    left,right=result
    lnorm,rnorm=([c['normal'] for c in side] for side in result)
    dots=(np.asarray(lnorm)@np.asarray(rnorm).T).ravel()
    average=[np.mean([c['point_m'] for c in side],axis=0) for side in (left,right)]
    return dict(frame=track,opposition_min_dot=float(dots.min()),
                paired_normals_below_minus_half=float(np.mean(dots<-.5)),
                finger_contact_centroid_separation_m=float(np.linalg.norm(average[0]-average[1])),
                both_contacts_mean_height_m=float((average[0][2]+average[1][2])/2), contacts=result)


def observe(factory, row, output):
    start=row['disturbed_event_start']
    def make(**args):
        env=factory(**args)
        step=env.step
        commands=0
        def watched(cmd):
            nonlocal commands
            value=step(cmd)
            commands+=1
            index=commands-10
            if start<=index<start+3:
                output.append(finger_contacts(env,index,row['target']))
            return value
        env.step=watched
        return env
    return make


def clean_event(row,spec,archive,env):
    from robosuite.utils.transform_utils import quat2axisangle

    candidates=[r for r in spec['records'] if r['episode']==row['episode']]
    source,=candidates
    assert source['split']=='train' and source['raw_demo']==row['clean_raw_demo']
    group=archive['data'][row['clean_raw_demo']]
    xml=group.attrs['model_file']
    xml=xml.decode() if isinstance(xml,bytes) else xml
    env.reset_from_xml_string(clean.probe.relocated(xml,(clean.probe.mine.VENDOR/'libero/libero').resolve()))
    samples=[]
    for index in range(row['clean_event_start'],row['clean_event_start']+3):
        obs=env.set_init_state(group['states'][index+1])
        registered=np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]
        target=np.r_[group['obs/ee_states'][index],group['obs/gripper_states'][index]]
        assert clean.qualified(registered,target,spec['limits'])
        samples.append(finger_contacts(env,index,row['target']))
    return samples


def run(root,shard):
    import h5py
    import torch
    from simulator_logging import prepare_simulator_logging
    from expanded_plus.protocol import CONFIG,VENDOR

    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['MUJOCO_GL']=='disable'
    plan=read(PLAN)
    assert all(sha(Path(p))==h for p,h in plan['sources'].items())
    cases=read(timing.LOCK)['cases']
    timing_results={r['case']:r['arms'] for r in read(timing.HERE/'closure_timing_CPU_7601260/verified.json')['rows']}
    assigned=defaultdict(list)
    for row in plan['matched']:
        if row['task']%6==shard:
            assigned[row['task']].append(row)
    output=root/f'shard_{shard}'
    output.mkdir()
    prepare_simulator_logging(output)
    torch.set_num_threads(1)
    os.environ['LIBERO_CONFIG_PATH']=str(CONFIG)
    # The Plus fork serves disturbed replays. Clean donor XML refers to the pinned original LIBERO asset tree.
    sys.path.insert(0,str(VENDOR))
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(VENDOR)
    specs=clean.checked()['tasks']
    results=[]
    for task, rows in assigned.items():
        spec=specs[str(task)]
        env=env_wrapper.ControlEnv(spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
        env.seed(0)
        env.reset()
        references={}
        try:
            with RetryRangeFile(spec['url'],byte_limit=72*1024**2) as stream,h5py.File(stream,'r') as archive:
                for row in rows:
                    key=(row['episode'],row['target'],row['clean_event_start'])
                    if key not in references:
                        references[key]=clean_event(row,spec,archive,env)
        finally:
            env.close()
        for row in rows:
            cid,offset=row['case'],row['offset']
            item=cases[cid]
            ref=item['reference']
            assert all(sha(Path(ref[k]))==cases[cid]['reference'][v] for k,v in (('actions','digest'),('initial','initial_digest')))
            tape=timing.alter(np.load(ref['actions'],allow_pickle=False),item['original_close'],offset)
            initial=np.load(ref['initial'],allow_pickle=False)
            seen=[]
            trial=timing.counterfactual(observe(env_wrapper.ControlEnv,row,seen),item,tape,initial)
            assert trial==timing_results[cid][str(offset)] and len(seen)==3
            key=(row['episode'],row['target'],row['clean_event_start'])
            results.append(dict(row, clean=references[key], disturbed=seen))
    write(output/'completed.json',dict(lock=sha(PLAN),rows=results,policy_rollouts=0,plus_training_inputs=0))


def report(root):
    plan=read(PLAN)
    paths=sorted(root.glob('shard_*/completed.json'))
    shards=[read(p) for p in paths]
    assert len(shards)==6 and all(s['lock']==sha(PLAN) for s in shards)
    rows=[r for s in shards for r in s['rows']]
    assert len(rows)==13 and {(r['case'],r['offset']) for r in rows}=={(r['case'],r['offset']) for r in plan['matched']}
    fields=('opposition_min_dot','paired_normals_below_minus_half','finger_contact_centroid_separation_m','both_contacts_mean_height_m')
    summary={arm:{field:median(median(frame[field] for frame in r[arm]) for r in rows) for field in fields}
             for arm in ('clean','disturbed')}
    write(root/'verified.json',dict(lock=sha(PLAN),sources={str(p):sha(p) for p in paths},rows=rows,
                                   summary=summary,independent_starts=8,policy_rollouts=0,plus_training_inputs=0))
    print('Paired descriptive geometry',summary,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('freeze','run','report'))
    p.add_argument('--root',type=Path)
    p.add_argument('--shard',type=int)
    a=p.parse_args()
    if a.mode=='freeze':
        freeze()
    elif a.mode=='run':
        run(a.root,a.shard)
    else:
        report(a.root)
