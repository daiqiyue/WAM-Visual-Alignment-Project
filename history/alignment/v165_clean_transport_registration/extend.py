"""Match two source tasks to original clean recordings before replaying labels."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import pyarrow.parquet as pq

from v33.common import ROOT, allocation, digest, now, sha, write
from v150_clean_demo_physics.link_drawer import REVISION, SPLIT
from v150_clean_demo_physics.prepare_reconstruction import LOCK as PREVIOUS, kept_actions
from v150_clean_demo_physics.range_h5 import RangeFile
from v164_clean_object_registration import probe


BASE = Path(__file__).resolve().parent
PLAN = BASE/'plan.json'
TASKS = {
    'moka': ('turn on the stove and put the moka pot on it','KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it'),
    'basket': ('put both the cream cheese box and the butter in the basket','LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket'),
}


def read(path):
    return json.loads(Path(path).read_bytes())


def prepare_task(task, dataset, source_episodes, output):
    import h5py

    _, bddl = TASKS[task]
    url = f'https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/resolve/{REVISION}/libero_10/{bddl}_demo.hdf5'
    by_length = {}
    originals = {}
    for row in source_episodes:
        episode=row['episode_index']
        path=dataset/f'data/chunk-000/episode_{episode:06d}.parquet'
        commands=np.stack(pq.read_table(path,columns=['action']).to_pandas()['action'])
        assert commands.shape==(row['length'],7) and np.isin(commands[:,6],[0,1]).all()
        by_length.setdefault(len(commands),[]).append(episode)
        originals[episode]=dict(row=row,path=path,commands=commands,matches=[])
    records=[]
    with RangeFile(url,byte_limit=96*1024**2) as remote,h5py.File(remote,'r') as f:
        raw=f['data']
        assert len(raw)==50
        for name in sorted(raw,key=lambda value:int(value.split('_')[1])):
            group=raw[name]
            cmds=group['actions'][:]
            indices=kept_actions(cmds)
            filtered=cmds[indices].copy()
            filtered[:,6]=(1-filtered[:,6])/2
            assert np.isin(filtered[:,6],[0,1]).all()
            for episode in by_length.get(len(filtered),[]):
                original=originals[episode]
                if np.max(np.abs(original['commands']-filtered))<1e-6:
                    original['matches'].append((name,indices,cmds[indices]))
        reverse=Counter(name for v in originals.values() for name,_,_ in v['matches'])
        for episode, item in originals.items():
            if len(item['matches'])!=1 or reverse[item['matches'][0][0]]!=1:
                continue
            name, indices, actions=item['matches'][0]
            state=raw[name]['states'][0]
            assert state.ndim==1 and np.isfinite(state).all()
            evidence=output/f'{task}_reset_{episode}.npz'
            np.savez_compressed(evidence,clean_raw_initial_state=state,expert_actions=actions,raw_frames=indices)
            views={}
            for camera in probe.CAMERAS:
                video=dataset/f'videos/chunk-000/observation.images.{camera}/episode_{episode:06d}.mp4'
                views[camera]=dict(path=str(video.relative_to(ROOT)),sha256=sha(video))
            records.append(dict(episode=episode,split=item['row']['split'],raw_demo=name,clean_steps=len(actions),
                                original_parquet=str(item['path'].relative_to(ROOT)),parquet_sha256=sha(item['path']),existing_videos=views,
                                source_input=str(evidence.relative_to(ROOT)),source_input_sha256=sha(evidence)))
        count=remote.downloaded
    omitted=sorted(set(originals)-{r['episode'] for r in records})
    return dict(bddl=bddl,official_source=url,range_bytes=count,records=records,unmatched=omitted,
                by_split=dict(Counter(r['split'] for r in records)),original_candidates=len(originals))


def prepare():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists()
    original=read(SPLIT)
    isolated=read(probe.BASE/'verified.json')
    assert isolated['summary']['train']['joint_pairs_move_2cm']>0 and isolated['summary']['validation']['joint_pairs_move_2cm']>0
    data=ROOT/'phase1/assets'/original['repo_id']
    job=os.environ['SLURM_JOB_ID']
    out=BASE/f'CPU_{job}';out.mkdir()
    results={}
    for key,(instruction,_) in TASKS.items():
        episodes=sorted((r for r in original['episodes'] if r['instruction']==instruction),key=lambda r:r['episode_index'])
        assert episodes and {r['split'] for r in episodes}=={'train','validation'}
        results[key]=prepare_task(key,data,episodes,out)
        write(out/f'{key}_linkage.json',results[key])
        print(key,results[key]['by_split'],len(results[key]['unmatched']),results[key]['range_bytes'],flush=True)
    prior=read(PREVIOUS)
    sources=(Path(__file__),SPLIT,PREVIOUS,probe.BASE/'verified.json',Path(probe.__file__))
    payload=dict(utc=now(),job=job,tasks=results,settings=prior['settings'],admission=prior['admission'],
                 sources={str(p):sha(p) for p in sources},only_original_clean=True,no_simulated_rgb_for_training=True,
                 no_policy_updates=True)
    payload['identity_sha256']=digest(payload)
    write(PLAN,payload)


def run(task):
    import torch
    from bind_egl_cuda import bind_egl_to_current_cuda
    from simulator_logging import prepare_simulator_logging

    dev=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    plan=read(PLAN)
    assert plan['only_original_clean'] and plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(p)==v for p,v in plan['sources'].items())
    job=os.environ['SLURM_JOB_ID']; out=BASE/f'{task}_{job}';out.mkdir()
    vendor=ROOT/'phase1/vendor/LIBERO'
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(vendor))
    prepare_simulator_logging(out)
    bind_egl_to_current_cuda(out/'binding')
    from libero.libero.envs import OffScreenRenderEnv

    probe.cv2.setNumThreads(1)
    item=plan['tasks'][task]
    env=OffScreenRenderEnv(bddl_file_name=str(vendor/'libero/libero/bddl_files/libero_10'/f"{item['bddl']}.bddl"),
                           camera_heights=256,camera_widths=256)
    env.seed(plan['settings']['seed'])
    results, rejected = [], []
    try:
        for case in item['records']:
            try:
                result=probe.replay(env,case,plan)
            except AssertionError:
                rejected.append(dict(episode=case['episode'],split=case['split'],error=traceback.format_exc()))
                write(out/'rejected.json',rejected)
                continue
            result['metrics']=probe.metric(result)
            evidence=out/f"episode_{case['episode']}.json";write(evidence,result)
            results.append(dict(episode=case['episode'],split=case['split'],metrics=result['metrics'],sha256=sha(evidence)))
            write(out/'progress.json',dict(episodes=len(results),last=results[-1]))
    finally:
        env.close()
    assert len(results)+len(rejected)==len(item['records'])
    write(out/'completed.json',dict(utc=now(),job=job,node=dev['NodeList'],task=task,plan=plan['identity_sha256'],results=results,rejected=rejected,
                                     original_clean_only=True, no_training=True, novel_policy_rollouts=0))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--task',choices=tuple(TASKS))
    args=cli.parse_args()
    prepare() if args.task is None else run(args.task)
