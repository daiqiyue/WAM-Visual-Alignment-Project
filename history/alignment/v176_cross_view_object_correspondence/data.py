"""Find simultaneous, validated views of two distinct objects in an original clean frame."""

from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from math import dist
import os
from pathlib import Path
import subprocess

from v33.common import ROOT,digest,now,sha,write
from v166_clean_object_motion_readout.probe import corroborated,read
from v170_clean_motion_presence.probe import PLAN as COVERAGE,sources as receipts


BASE=Path(__file__).resolve().parent
PLAN=BASE/'plan.json'
SPLIT=ROOT/'dataset_split_v3.json'
VIEWS=('image','wrist_image')


def frame_pairs(episode,spec):
    for row in sorted(episode['rows'],key=lambda r:digest([176,spec['episode_index'],r['frame']])):
        visible=[]
        for obj in sorted(row['views']):
            if corroborated(row,obj):
                centers=[row['views'][obj][v]['simulated_silhouette_center_px'] for v in VIEWS]
                assert all(0<=c<256 for xy in centers for c in xy)
                visible.append((obj,centers))
        pairs=[(a,b) for a,b in combinations(visible,2) if all(dist(u,v)>=256/14 for u,v in zip(a[1],b[1],strict=True))]
        if pairs:
            a,b=min(pairs,key=lambda pair:digest([176,spec['episode_index'],row['frame'],pair]))
            same_kind=a[0].rsplit('_',1)[0]==b[0].rsplit('_',1)[0]
            orientation=int(digest([176,'side',spec['episode_index'],row['frame']])[:8],16)%2
            yield dict(window=dict(episode_index=spec['episode_index'],frame=row['frame'],task_index=spec['task_index'],split=spec['split']),
                       centers=[a[1],b[1]],same_kind=same_kind,swap_wrist=bool(orientation))


def coverage(rows):
    return dict(windows=len(rows),episodes=len({r['window']['episode_index'] for r in rows}),
                task_windows=dict(Counter(str(r['window']['task_index']) for r in rows)),
                same_kind_windows=sum(r['same_kind'] for r in rows),
                same_kind_episodes=len({r['window']['episode_index'] for r in rows if r['same_kind']}))


def freeze(save=True):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists()
    original=read(COVERAGE); assert original['original_clean_only'] and all(sha(f)==h for f,h in original['sources'].items())
    index={r['episode_index']:r for r in read(SPLIT)['episodes']}
    files,_=receipts(); source=[Path(__file__),SPLIT,COVERAGE,BASE/'probe.py',BASE/'audit.py',
                              ROOT/'alignment/v171_same_scene_object_motion/probe.py']
    rows={'train':[],'validation':[]}
    for task,packet in sorted(files.items()):
        prev=read(packet);job=prev['job']; source.append(packet)
        state=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobIDRaw,State,ExitCode'],text=True).splitlines()
        assert state.count(f'{job}|COMPLETED|0:0')==1 and prev['original_clean_only'] and prev['no_training']
        for item in prev['results']:
            ep=item['episode']; evidence=packet.parent/f'episode_{ep}.json';assert sha(evidence)==item['sha256']; source.append(evidence)
            record=read(evidence);spec=index[ep]
            assert record['split']==spec['split']==item['split'] and task==f"t{spec['task_index']:02d}"
            rows[spec['split']].extend(list(frame_pairs(record,spec))[:6])
    meta={k:coverage(v) for k,v in rows.items()}; print(meta,flush=True)
    assert not {r['window']['episode_index'] for r in rows['train']} & {r['window']['episode_index'] for r in rows['validation']}
    assert all(rows.values()) and all({r['swap_wrist'] for r in v}=={False,True} for v in rows.values())
    if save:
        p=dict(utc=now(),original_clean_only=True,coverage=meta,rows=rows,sources={str(f):sha(f) for f in source},
               experiment='simultaneous identification of the same physical object across cameras; same-scene alternatives; fixed split')
        p['identity_sha256']=digest(p);write(PLAN,p)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');args=p.parse_args();freeze(not args.check)
