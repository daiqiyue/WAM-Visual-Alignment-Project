"""Register dense object support to the unchanged clean demonstration images."""

from argparse import ArgumentParser
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, digest, now, sha, write


BASE = Path(__file__).resolve().parent
PLAN = BASE/'plan.json'
OBJECTS = BASE.parent/'v170_clean_motion_presence/plan.json'
REGISTRATION = BASE.parent/'v169_clean_object_coverage'
EXTENSION = BASE.parent/'v165_clean_transport_registration'
CAMERAS = ('image','wrist_image')
GRID = 14
STRIDE = 8


def read(path):
    return json.loads(Path(path).read_text())


def coverage_grid(mask):
    import cv2

    assert mask.shape==(256,256) and mask.dtype==np.bool_
    resized=cv2.resize(mask.astype(np.float32),(224,224),interpolation=cv2.INTER_AREA)
    grid=resized.reshape(GRID,16,GRID,16).mean(axis=(1,3))
    assert 0<=grid.min() and grid.max()<=1 and abs(float(grid.mean())-mask.mean())<1e-6
    return np.rint(grid*65535).astype(np.uint16)


def freeze():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists()
    labels=read(OBJECTS); original=read(ROOT/'dataset_split_v3.json')
    assert labels['original_clean_only'] and labels['policy_updates']==0
    originals={e['episode_index']:e for e in original['episodes']}
    support=defaultdict(lambda: defaultdict(set))
    for partition,rows in labels['rows'].items():
        for row in rows:
            w=row['window']; episode=w['episode_index']; frame=w['frame']; out=originals[episode]
            assert out['split']==w['split']==partition and w['task_index']==out['task_index']
            assert frame%STRIDE==0 and frame+STRIDE<out['length']
            # Keep the current support for every labelled original window; the other
            # object at the same time is retained only if it has its own registration.
            support[w['task_index']][episode].add(frame)
    sources={}
    tasks=[]
    original_evidence={int(Path(k).stem.split('_')[-1]):(Path(k),h) for k,h in labels['sources'].items()
                       if Path(k).name.startswith('episode_')}
    for task,episodes in sorted(support.items()):
        tag=f't{task:02d}'
        source=EXTENSION/'plan.json' if task in (3,7) else REGISTRATION/f'plan_{tag}.json'
        p=read(source); assert p['only_original_clean'] and p['no_policy_updates']
        scenario={3:'moka',7:'basket'}.get(task,tag)
        fixed=p['tasks'][scenario]
        cases=[]
        for case in fixed['records']:
            episode=case['episode']
            if episode not in episodes:
                continue
            archived,known=original_evidence[episode]
            assert sha(archived)==known
            old=read(archived)
            assert old['episode']==episode and old['split']==case['split']
            assert episodes[episode] <= {r['frame'] for r in old['rows']}
            cases.append(dict(replay=case, frames=sorted(episodes[episode]), registration=str(archived), registration_sha256=known))
        assert len(cases)==len(episodes)
        sources[str(source)]=sha(source)
        tasks.append(dict(task=task,bddl=fixed['bddl'],settings=p['settings'],admission=p['admission'],cases=cases))
    assert [p['task'] for p in tasks]==list(range(10))
    essential=(Path(__file__),BASE/'REPLAY_GPU.sbatch',BASE/'AUDIT_CPU.sbatch',BASE/'audit.py',OBJECTS,ROOT/'dataset_split_v3.json',
               BASE.parent/'v164_clean_object_registration/probe.py')
    sources.update({str(f):sha(f) for f in essential})
    p=dict(utc=now(),original_clean_only=True,sources=sources,tasks=tasks,pixel_grid=GRID,cameras=list(CAMERAS),
           label_admission='Current replay passes existing original RGB and pose guards; area, centroid and world position also reproduce archived registration.',
           new_rgb_inputs=False,new_policy_rollouts=False)
    p['identity_sha256']=digest(p)
    write(PLAN,p)
    print('frozen tasks:',[(t['task'],len(t['cases'])) for t in tasks],flush=True)


def checked():
    p=read(PLAN)
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert p['original_clean_only'] and not p['new_rgb_inputs'] and not p['new_policy_rollouts']
    assert all(sha(f)==h for f,h in p['sources'].items())
    return p


def admitted_view(previous, current, subject, camera):
    a=previous['views'][subject][camera]; b=current['views'][subject][camera]
    if not previous['pose_ok'] or not current['pose_ok'] or not a['accepted'] or not b['accepted']:
        return False
    return (a['visible_pixels']==b['visible_pixels'] and
            np.allclose(a['simulated_silhouette_center_px'],b['simulated_silhouette_center_px'],rtol=0,atol=1e-7) and
            np.allclose(previous['replay_object_xyz'][subject],current['replay_object_xyz'][subject],rtol=0,atol=1e-7))


def run():
    import torch
    from bind_egl_cuda import bind_egl_to_current_cuda
    from simulator_logging import prepare_simulator_logging
    from v164_clean_object_registration import probe

    assert 'H100' in torch.cuda.get_device_name().upper()
    p=checked(); task=p['tasks'][int(os.environ['SLURM_ARRAY_TASK_ID'])]
    job=os.environ['SLURM_JOB_ID']; index=task['task']; out=BASE/f'GPU_{job}_t{index:02d}';out.mkdir()
    vendor=ROOT/'phase1/vendor/LIBERO'
    os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'phase1/configs/libero')
    sys.path.insert(0,str(vendor))
    prepare_simulator_logging(out);bind_egl_to_current_cuda(out/'binding')
    from libero.libero.envs import OffScreenRenderEnv

    probe.cv2.setNumThreads(1)
    environment=OffScreenRenderEnv(bddl_file_name=str(vendor/'libero/libero/bddl_files/libero_10'/f"{task['bddl']}.bddl"),
                                  camera_heights=256,camera_widths=256)
    environment.seed(task['settings']['seed'])
    corroborate=probe.corroborate

    def dense(registered, original, mask):
        value=corroborate(registered,original,mask)
        if value['accepted']:
            value['coverage']=coverage_grid(mask).reshape(-1).tolist()
        return value

    evidence=[]
    masks=[]
    disagreements=[]
    try:
        with patch.object(probe,'corroborate',dense):
            for selected in task['cases']:
                case=selected['replay']; ep=case['episode']
                archived=Path(selected['registration']); assert sha(archived)==selected['registration_sha256']
                prior={r['frame']:r for r in read(archived)['rows']}
                sample=probe.replay(environment,case,task)
                current={r['frame']:r for r in sample['rows']}
                assert set(prior)==set(current)
                for frame in selected['frames']:
                    old=prior[frame]; here=current[frame]
                    assert set(old['views'])==set(here['views'])
                    for subject,cameras in old['views'].items():
                        for camera,view in cameras.items():
                            if not old['pose_ok'] or not view['accepted']:
                                continue
                            rec=dict(episode=ep,split=case['split'],frame=frame,object=subject,camera=camera)
                            if not admitted_view(old,here,subject,camera):
                                disagreements.append(rec);continue
                            coverage=here['views'][subject][camera]['coverage']
                            evidence.append(dict(rec,pixel_area=view['visible_pixels'])); masks.append(coverage)
                print(ep,len(evidence),len(disagreements),flush=True)
    finally:
        environment.close()
    assert len(set((r['episode'],r['frame'],r['object'],r['camera']) for r in evidence))==len(evidence)
    archive=out/'grid.npz'
    np.savez_compressed(archive,coverage=np.asarray(masks,dtype=np.uint16).reshape(-1,GRID*GRID))
    write(out/'completed.json',dict(utc=now(),job=job,node=os.environ['SLURMD_NODENAME'],task=index,plan=p['identity_sha256'],
              coverage=str(archive),coverage_sha256=sha(archive),rows=evidence,rejected_registrations=disagreements,
              actual_episodes=len(task['cases']),synthetic_rgb_persisted=0,new_policy_rollouts=0,policy_updates=0))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--freeze',action='store_true');args=cli.parse_args()
    freeze() if args.freeze else run()
