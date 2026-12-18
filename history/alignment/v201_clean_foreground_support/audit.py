"""Verify registered foreground labels and measure coverage beyond the centre tiles."""

from collections import Counter, defaultdict
from pathlib import Path
import subprocess
import sys

import numpy as np

from v33.common import now, sha, write

from .masks import BASE, GRID, checked, read


def main(array):
    p=checked()
    lines=subprocess.check_output(['sacct','-X','-j',array,'-n','-P','-o',
                    'JobIDRaw,JobID,State,ExitCode,NodeList'],text=True).splitlines()
    jobs={}
    for line in lines:
        raw,label,status,code,node=line.split('|')
        prefix,delimiter,index=label.partition('_')
        if prefix==array and delimiter and index.isdecimal():
            assert status=='COMPLETED' and code=='0:0'
            jobs[int(index)]=(raw,node)
    assert set(jobs)==set(range(10))
    axis=(np.arange(GRID)+.5)*256/GRID-.5
    xx,yy=np.meshgrid(axis,axis)
    centers=np.stack([xx.ravel(),yy.ravel()],axis=1)
    sources={}
    aggregate={}
    clean_sets=defaultdict(set)
    for entry in p['tasks']:
        task=entry['task']; job,node=jobs[task]
        source=BASE/f'GPU_{job}_t{task:02d}'/'completed.json'
        data=read(source)
        assert data['job']==job and data['node']==node and data['task']==task and data['plan']==p['identity_sha256']
        assert data['policy_updates']==data['new_policy_rollouts']==data['synthetic_rgb_persisted']==0
        assert data['actual_episodes']==len(entry['cases']) and sha(data['coverage'])==data['coverage_sha256']
        sources[str(source)]=sha(source)
        with np.load(data['coverage'],allow_pickle=False) as result:
            grids=result['coverage']
        assert grids.shape==(len(data['rows']),GRID*GRID) and grids.dtype==np.uint16
        registries={selected['replay']['episode']:(selected,{}) for selected in entry['cases']}
        for details,frames in registries.values():
            reference=Path(details['registration'])
            assert sha(reference)==details['registration_sha256']
            frames.update({r['frame']:r for r in read(reference)['rows']})
        counters=defaultdict(Counter)
        measured=defaultdict(list)
        accepted=set()
        for row,grid in zip(data['rows'],grids,strict=True):
            ep,frame,name,camera,split=(row[k] for k in ('episode','frame','object','camera','split'))
            details,reference=registries[ep]
            old=reference[frame]; view=old['views'][name][camera]
            assert old['pose_ok'] and view['accepted'] and row['pixel_area']==view['visible_pixels']
            assert frame in details['frames'] and split==details['replay']['split']
            identity=(ep,frame,name,camera)
            assert identity not in accepted
            accepted.add(identity); clean_sets[split].add(ep)
            count=counters[split]
            count['labelled_views']+=1; count[camera]+=1
            mass=grid.astype(np.float64)
            reconstructed=mass.mean()*256**2/65535
            assert abs(reconstructed-row['pixel_area'])<=.52 and mass.sum()>0
            near=np.argpartition(np.square(centers-np.asarray(view['simulated_silhouette_center_px'])).sum(axis=1),3)[:4]
            measured[split].append(float(mass[near].sum()/mass.sum()))
        for row in data['rejected_registrations']:
            ep,frame,name,camera=(row[k] for k in ('episode','frame','object','camera'))
            assert (ep,frame,name,camera) not in accepted
            counters[row['split']]['rejected']+=1
        aggregate[str(task)]={split:dict(counters[split],median_mass_in_four_nearest_tiles=np.median(measured[split]).item() if measured[split] else None)
                             for split in ('train','validation')}
    assert not clean_sets['train'] & clean_sets['validation']
    dest=BASE/'verified.json';assert not dest.exists()
    write(dest,dict(utc=now(),array=array,plan=p['identity_sha256'],original_clean_only=True,sources=sources,by_task=aggregate,
                    episodes={s:len(episodes) for s,episodes in clean_sets.items()},new_policy_rollouts=0,policy_updates=0))
    print(aggregate,flush=True)


if __name__=='__main__':
    main(sys.argv[1])
