"""Check train-only support for receiver-relative alignment earlier in transport."""

from argparse import ArgumentParser
from collections import Counter,defaultdict
import os
from pathlib import Path
import sys

import numpy as np

from research_week_20261204.camera_geometry_gate.qualify import ALIGN,read,sha,write
from research_week_20261204.placement_pose_retrieval import expanded


HERE=Path(__file__).resolve().parent
PLAN=HERE/'clean_label_execution.json'
POSE_LOCK=expanded.LOCK
LEADS=(64,48,32,16)


def freeze():
    source=read(POSE_LOCK)
    assert source['plus_training_inputs']==0
    files=[Path(__file__),HERE/'CLEAN_LABELS.sbatch',POSE_LOCK,Path(expanded.__file__),
           ALIGN/'v318_original_grasp_events/plan.json',
           ALIGN/'v149_background_contact_replay/replay.py',ALIGN.parent/'dataset_split_v3.json']
    files.extend(expanded.original.LIBRARY/f'task_{i}/verified.json' for i in range(10))
    expected=read(ALIGN.parent/'dataset_split_v3.json')['episodes']
    train={record['episode_index'] for record in expected if record['split']=='train'}
    ids=set()
    for task in range(10):
        original=read(expanded.original.LIBRARY/f'task_{task}'/'verified.json')
        assert not set(original['train_ids'])&set(original['val_ids'])
        ids.update(original['train_ids'])
    assert ids==train and len(train)==308
    write(PLAN,dict(sources={str(p):sha(p) for p in files},tasks=10,train_ids=sorted(ids),
                    leads=list(LEADS),plus_training_inputs=0,rendered_images=0))
    print('Frozen original clean label expansion',sha(PLAN),flush=True)


def extract(task,out):
    import h5py
    import torch
    from scipy.spatial.transform import Rotation
    from research_week_20261204.placement_settle.bank import position
    from research_week_20261204.release_orientation.measure import make_pose
    from research_week_20261204.scene_visual.validate import RangeFile,labels
    from simulator_logging import prepare_simulator_logging
    from v149_background_contact_replay.replay import Trace

    plan=read(PLAN)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and all(sha(Path(p))==h for p,h in plan['sources'].items())
    assert plan['leads']==list(LEADS) and plan['plus_training_inputs']==0
    torch.set_num_threads(1)
    root=out/f'task_{task}'
    root.mkdir()
    prepare_simulator_logging(root)
    bank=expanded.original.LIBRARY/f'task_{task}'
    split=read(bank/'verified.json')
    windows,exemplars=expanded.expanded_exemplars(task,split)
    known={int(e) for e in split['train_ids']}
    assert known<=set(plan['train_ids'])
    spec=labels.checked()['tasks'][str(task)]
    assert 'libero_10' in spec['url'].lower() and 'libero-plus' not in spec['url'].lower()
    records={r['episode']:r for r in spec['records']}
    vendor=labels.probe.mine.VENDOR
    sys.path.insert(0,str(vendor))
    os.environ['LIBERO_CONFIG_PATH']=str(labels.ROOT/'phase1/configs/libero')
    from libero.libero.envs import env_wrapper

    assert Path(env_wrapper.__file__).resolve().is_relative_to(vendor)
    env=env_wrapper.ControlEnv(bddl_file_name=spec['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
    env.seed(7)
    env.reset()
    missed=Counter()
    points=[]
    try:
        with RangeFile(spec['url'],byte_limit=512*1024**2) as stream,h5py.File(stream,'r') as database:
            for episode,events in sorted(windows.items()):
                e=records[episode]
                assert e['split']=='train' and episode in known
                demo=database['data'][e['raw_demo']]
                xml=demo.attrs['model_file']
                if isinstance(xml,bytes):
                    xml=xml.decode()
                env.reset_from_xml_string(labels.probe.relocated(xml,(vendor/'libero/libero').resolve()))
                trace=Trace(env)
                for opening,item in sorted(events.items()):
                    assert item['episode']==episode and item['frame']==opening and tuple(item['goal']) in exemplars
                    assert demo['actions'][opening+1,6]<0
                    subject,receiver=item['goal'][1:]
                    body=trace.names.index(trace.subject_bodies[subject])
                    for lead in LEADS:
                        frame=opening-lead
                        if frame<0:
                            missed[f'lead_{lead}_before_start']+=1
                            continue
                        observation=env.set_init_state(demo['states'][frame+1])
                        pose=make_pose(observation)
                        stored=np.r_[demo['obs/ee_states'][frame],demo['obs/gripper_states'][frame]]
                        if not labels.qualified(pose,stored,spec['limits']):
                            missed[f'lead_{lead}_pose_registration']+=1
                            continue
                        trace.samples.clear()
                        trace.record(env,None)
                        if trace.samples[-1][1][body]!=3:
                            missed[f'lead_{lead}_no_bilateral_contact']+=1
                            continue
                        obj,dest=position(env,subject),position(env,receiver)
                        local=Rotation.from_rotvec(pose[3:6]).inv().apply(obj-pose[:3])
                        points.append(dict(episode=episode,task=task,goal=item['goal'],opening=opening,
                                           frame=frame,lead=lead,raw_demo=e['raw_demo'],
                                           pose=pose.tolist(),receiver_relative=(obj-dest).tolist(),
                                           hand_relative=local.tolist()))
    finally:
        env.close()
    write(root/'labels.json',dict(plan=sha(PLAN),task=task,rows=points,missed=dict(missed),
                                  train_ids=sorted(known),new_policy_rollouts=0,plus_training_inputs=0))
    print('Completed clean labels',task,len(points),dict(missed),flush=True)


def report(out):
    files=sorted(out.glob('task_*/labels.json'))
    assert len(files)==10
    rows=[]
    missed=Counter()
    training=set()
    for path in files:
        item=read(path)
        assert item['plan']==sha(PLAN) and not item['plus_training_inputs']
        training.update(item['train_ids'])
        rows.extend(item['rows'])
        missed.update(item['missed'])
    assert sorted(training)==read(PLAN)['train_ids']
    coverage=defaultdict(set)
    for row in rows:
        coverage[(row['lead'],row['task'],*row['goal'])].add(row['episode'])
    per_lead={}
    for lead in LEADS:
        possible={key:v for key,v in coverage.items() if key[0]==lead}
        per_lead[str(lead)]=dict(labeled_frames=sum(r['lead']==lead for r in rows),
            supported_roles=sum(len(v)>=5 for v in possible.values()),
            distinct_episodes=len({r['episode'] for r in rows if r['lead']==lead}))
    write(out/'verified.json',dict(plan=sha(PLAN),train_episodes=len(training),by_lead=per_lead,
                  missed=missed,files={str(p):sha(p) for p in files},plus_training_inputs=0,new_policy_rollouts=0))
    print(per_lead,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','extract','report'))
    parser.add_argument('out',type=Path,nargs='?')
    parser.add_argument('task',type=int,nargs='?')
    args=parser.parse_args()
    if args.mode=='freeze':
        freeze()
    elif args.mode=='extract':
        extract(args.task,args.out)
    else:
        report(args.out)
