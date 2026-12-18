"""Pair seen original-clean object masks before and after their image position changes."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from v33.common import ROOT,digest,now,sha,write
from v166_clean_object_motion_readout.probe import read,slurm_done
from v184_query_free_wrist_policy import production as wrist
from v201_clean_foreground_support import masks


BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'
HOPS=(8,16,24)
VIEWS=('image','wrist_image')
DIM=64
SEED=20901
SHIFT=(5,7)
Y,X=np.unravel_index(np.arange(196),(14,14))
XY=(np.stack((X,Y),axis=-1).astype(np.float64)+.5)/14


def pack(grid):
    support=np.flatnonzero(grid)
    return [support.tolist(),grid[support].astype(np.int64).tolist()]


def center(grid):
    return (grid@XY/grid.sum()).tolist()


def select_frames(poses,group,start,times,all_masks,task):
    split,ep,camera,subject=group
    a=poses[group][start]
    for gap in HOPS:
        end=start+gap
        if end not in times:
            continue
        true=poses[group][end]
        others=all_masks[split,ep,camera,end]
        union=np.maximum.reduce(list(others.values()))
        vacant=np.where(union==0,a,0)
        if vacant.sum() < .55*a.sum():
            continue
        opposite=[]
        for other,shape in others.items():
            if other==subject:
                continue
            ratio=shape.sum()/true.sum()
            overlap=np.minimum(shape,true).sum()/min(shape.sum(),true.sum())
            if .25<=ratio<=4 and overlap<=.10:
                opposite.append((abs(float(np.log(ratio))),other,shape))
        wrong=min(opposite,key=lambda pair: pair[:2]) if opposite else None
        return dict(window=dict(episode_index=ep,frame=start,task_index=task,split=split),end=end,camera=camera,subject=subject,
                    anchor=pack(a),positive=pack(true),vacated=pack(vacant),
                    other=pack(wrong[2]) if wrong else None,
                    other_name=wrong[1] if wrong else None,centers=[center(a),center(true),center(vacant),
                                                                   center(wrong[2]) if wrong else None])
    return None


def freeze():
    confirmation=masks.BASE/'verified.json'
    proof=read(confirmation)
    assert proof['original_clean_only'] and proof['plan']==masks.checked()['identity_sha256']
    recovered=masks.BASE/'endpoint_rescue_submission.json'
    slurm_done(read(recovered)['audit'])
    base=wrist.OUT/'GPU_7205171'/'completed.json'
    done=read(base)
    assert done['original_clean_only'] and done['no_teacher_in_policy'] and done['coverage']['unique_episodes']==308
    assert done['point']['step']==10000 and done['point']['full_restore_exact']
    slurm_done(done['job'])
    training=wrist.checked()
    assert done['plan']==training['identity_sha256']
    files=[Path(__file__),BASE/'extract.py',BASE/'fit.py',BASE/'EXTRACT_GPU.sbatch',BASE/'FIT_CPU.sbatch',
           confirmation,recovered,base,wrist.PLAN,ROOT/'dataset_split_v3.json']
    episodes={r['episode_index']:r for r in read(files[-1])['episodes']}
    shape=defaultdict(dict)
    frame_objects=defaultdict(dict)
    for receipt,checksum in proof['sources'].items():
        assert sha(receipt)==checksum
        parsed=read(receipt)
        grids=Path(parsed['coverage'])
        assert sha(grids)==parsed['coverage_sha256'] and parsed['plan']==proof['plan']
        files.extend((Path(receipt),grids))
        with np.load(grids,allow_pickle=False) as file:
            values=file['coverage']
        for row,grid in zip(parsed['rows'],values,strict=True):
            split,ep,frame,name,camera=(row[k] for k in ('split','episode','frame','object','camera'))
            camera=VIEWS.index(camera)
            assert episodes[ep]['split']==split and episodes[ep]['task_index']==parsed['task'] and grid.sum()>0
            assert frame not in shape[split,ep,camera,name]
            shape[split,ep,camera,name][frame]=grid
            frame_objects[split,ep,camera,frame][name]=grid
    by_episode=defaultdict(list)
    for group,times in shape.items():
        for frame in sorted(times):
            member=select_frames(shape,group,frame,times,frame_objects,episodes[group[1]]['task_index'])
            if member is not None:
                by_episode[group[1],group[2]].append(member)
    rows={'train':[],'validation':[]}
    for (_,camera),members in sorted(by_episode.items()):
        assert all(r['camera']==camera for r in members)
        ordered=sorted(members,key=lambda r:digest([209,r['window'],r['camera'],r['subject']]))
        for row in ordered[:4]:
            rows[row['window']['split']].append(row)
    summary={s:dict(pairs=len(v),episodes=len({r['window']['episode_index'] for r in v}),
                    tasks=sorted({r['window']['task_index'] for r in v}),
                    cameras=dict(Counter(r['camera'] for r in v)),other_object_decoys=sum(r['other'] is not None for r in v))
             for s,v in rows.items()}
    assert summary['train']['tasks']==list(range(10)) and summary['validation']['tasks']==list(range(10)),summary
    assert not {r['window']['episode_index'] for r in rows['train']} & {r['window']['episode_index'] for r in rows['validation']}
    locked=dict(utc=now(),original_clean_only=True,records=rows,coverage=summary,hops=list(HOPS),movement_mask_minimum=.55,
                policy_checkpoint=done['point'],policy_plan=str(wrist.PLAN),dim=DIM,seed=SEED,
                sources={str(f):sha(f) for f in files})
    locked['identity_sha256']=digest(locked)
    assert not PLAN.exists()
    write(PLAN,locked)
    print(summary,flush=True)


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and all(sha(f)==h for f,h in p['sources'].items())
    return p


if __name__=='__main__':
    freeze()
