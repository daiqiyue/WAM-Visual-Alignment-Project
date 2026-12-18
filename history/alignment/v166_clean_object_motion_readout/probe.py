"""Test future object-motion readout from the actor's current native video memory."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from math import dist
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation

from v33.common import ROOT, allocation, digest, now, sha, write


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
DRAWER = ROOT / 'alignment/v164_clean_object_registration/GPU_7201687'
EXTENSION = ROOT / 'alignment/v165_clean_transport_registration'
GROUPS = ('drawer','moka','basket')
MODELS = ('pose_task','h17_current','first_reader_current')
HORIZON = 8


def read(path):
    return json.loads(Path(path).read_bytes())


def slurm_done(job):
    state=subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobID,State,ExitCode'],text=True).strip()
    assert state==f'{job}|COMPLETED|0:0', state


def corroborated(row, object_name):
    pose = row['position_error_m']<=.002 and row['orientation_error_rad']<=.02 and row['aperture_error_m']<=.002
    assert pose==row['pose_ok']
    views=row['views'][object_name]
    assert set(views)=={'image','wrist_image'}
    result=[]
    for evidence in views.values():
        cosine=evidence.get('gradient_cosine',0.)
        corner_error=evidence.get('median_corner_displacement')
        accepted=cosine>=.60 and cosine-max(evidence.get('wrong_shifts',[1.]))>=.15 and evidence.get('n_corners',0)>=3
        accepted=accepted and corner_error is not None and corner_error<=2.
        assert accepted==evidence['accepted']
        result.append(accepted)
    return pose and all(result)


def schedule(group, episode, spec):
    frames={r['frame']:r for r in episode['rows']}
    examples=[]
    for name in sorted(next(iter(frames.values()))['views']):
        valid={t:r for t,r in frames.items() if corroborated(r,name)}
        for t,start in valid.items():
            if t+HORIZON not in valid:
                continue
            a=start['replay_object_xyz'][name];b=valid[t+HORIZON]['replay_object_xyz'][name]
            examples.append(dict(group=group,object=name,moves=dist(a,b)>=.02,world_delta=(np.asarray(b)-a).tolist(),
                                 window=dict(episode_index=spec['episode_index'],frame=t,task_index=spec['task_index'],split=spec['split'])))
    # Give only one vote per representative time for an object, balance phases before fitting.
    selected=[]
    for moves in (False,True):
        subset=[r for r in examples if r['moves']==moves]
        subset.sort(key=lambda r:digest([166,r['object'],r['window']]))
        selected.extend(subset[:4])
    return examples,selected


def counts(rows):
    return dict(windows=len(rows),demos=len({r['window']['episode_index'] for r in rows}),
                moving=sum(r['moves'] for r in rows),moving_demos=len({r['window']['episode_index'] for r in rows if r['moves']}),
                by_object=dict(Counter(r['object'] for r in rows)))


def freeze(drawer_only):
    split_file=ROOT/'dataset_split_v3.json'; specs={r['episode_index']:r for r in read(split_file)['episodes']}
    receipts={'drawer':DRAWER/'completed.json'}
    if not drawer_only:
        jobs=read(EXTENSION/'submission.json')
        receipts.update({task:EXTENSION/f'{task}_{jobs[task]}'/'completed.json' for task in GROUPS[1:]})
    rows={'train':[],'validation':[]}
    coverage=defaultdict(dict);files=[split_file,Path(__file__),BASE/'audit.py',BASE/'PROBE_GPU.sbatch']
    for group,path in receipts.items():
        receipt=read(path); slurm_done(receipt['job']); files.append(path)
        assert receipt.get('only_original_clean',receipt.get('original_clean_only'))
        if group!='drawer':
            plan=read(EXTENSION/'plan.json')
            assert receipt['plan']==plan['identity_sha256'] and receipt['task']==group
            requested={r['episode'] for r in plan['tasks'][group]['records']}
            assert {r['episode'] for r in receipt['results']+receipt['rejected']}==requested
        possible,selected=defaultdict(list),defaultdict(list)
        for r in receipt['results']:
            evidence=path.parent/f"episode_{r['episode']}.json"
            assert sha(evidence)==r['sha256']
            files.append(evidence)
            episode=read(evidence);spec=specs[r['episode']];split=r['split']
            assert episode['episode']==spec['episode_index'] and split==episode['split']==spec['split']
            options,keep=schedule(group,episode,spec)
            possible[split].extend(options);selected[split].extend(keep);rows[split].extend(keep)
        for split in rows:
            coverage[group][split]=dict(available=counts(possible[split]),assigned=counts(selected[split]))
    assert not {r['window']['episode_index'] for r in rows['train']} & {r['window']['episode_index'] for r in rows['validation']}
    assert all(len({(r['object'],r['window']['episode_index'],r['window']['frame']) for r in selected})==len(selected) for selected in rows.values())
    value=dict(utc=now(),coverage=coverage,rows=rows,horizon=HORIZON,drawer_only=drawer_only,
               primary='paired episode-macro 3D displacement error on motion endpoints; report still error and AUROC',
               train_split_only_for_fit=True,original_clean_only=True,policy_weight_updates=0,
               sources={str(file):sha(file) for file in files})
    value['identity_sha256']=digest(value)
    target=BASE/'drawer_only_verified.json' if drawer_only else PLAN
    assert not target.exists()
    write(target,value)
    print(json.dumps(coverage),flush=True)


def run():
    import torch
    from torch.nn import functional as F
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v124_future_noise_medoid.screen import checked as native_plan, restore
    from v128_clean_motion_prior.retrieval import pose
    from v137_event_waypoint.mine import fit
    from v157_clean_carried_regions.probe import assert_reader

    device=allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    data=read(PLAN)
    assert data['identity_sha256']==digest({k:v for k,v in data.items() if k!='identity_sha256'})
    assert all(sha(p)==h for p,h in data['sources'].items()) and not data['drawer_only']
    job=os.environ['SLURM_JOB_ID'];out=BASE/f'GPU_{job}';out.mkdir()
    if any(not rows or len({r['moves'] for r in rows})<2 for rows in data['rows'].values()):
        write(out/'insufficient.json',dict(job=job,coverage=data['coverage'],reason='motion and still endpoints unavailable in both splits'))
        return
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    rt=restore(out/'runtime',native_plan());rt.model.eval()
    initial=fingerprint(rt.model)
    random_features=torch.randn((2048,32),generator=torch.Generator().manual_seed(16600)).cuda()/32**.5
    names=sorted({r['object'] for r in data['rows']['train']}); names_index={name:i for i,name in enumerate(names)}
    id_features=np.eye(len(names))

    def pool(tokens):
        assert tokens.shape==(1,784,2048)
        fields=tokens.reshape(2,14,28,2048)[0].float().reshape(14,2,14,2048).permute(1,3,0,2)
        pooled=F.avg_pool2d(fields,7).permute(0,2,3,1)
        return (F.layer_norm(pooled,(2048,))@random_features).cpu().numpy().ravel()

    def extract(split):
        dataset=Windows(split)
        samples,labels,kept=[],[],[]
        cache={}
        for row in data['rows'][split]:
            if row['object'] not in names_index:
                continue
            window=row['window']; key=(window['episode_index'],window['frame']); seed=166000+10000*key[0]+key[1]
            if key not in cache:
                item=dataset.at(window)
                with torch.no_grad():
                    hidden,info=rt.action_conditioning_pass(item['current'],seed)
                    assert not info['GT_future_in_condition'] and info['camera_order']==['external','wrist']
                    reader=rt.memories(hidden,item['current'])[0]
                    if not cache:
                        assert_reader(rt,item,seed,reader)
                    cache[key]=(item['current'].proprio,pool(hidden[17]),pool(reader))
            state,h17,reader=cache[key]
            # The replay object delta is only a label; no replay position is used in any feature.
            body=Rotation.from_rotvec(state[3:6]).inv().apply(row['world_delta'])
            blind=np.r_[pose(state[None])[0],np.eye(10)[window['task_index']],id_features[names_index[row['object']]]]
            samples.append((blind,h17,reader));labels.append(np.r_[body,row['moves']]);kept.append(row)
        return tuple(np.stack(v) for v in zip(*samples,strict=True)),np.stack(labels),kept

    train,y,train_rows=extract('train'); valid,z,val_rows=extract('validation')
    assert fingerprint(rt.model)==initial and rt.teacher is None
    scores={}
    for i,method in enumerate(MODELS):
        a,b=(d[0] if not i else np.concatenate((d[0],d[i]),axis=1) for d in (train,valid))
        guess=fit(a,y,b)
        scores[method]=guess.tolist()
    write(out/'completed.json',dict(utc=now(),job=job,plan=data['identity_sha256'],coverage=data['coverage'],models=scores,
                                    train_demo_count=len({r['window']['episode_index'] for r in train_rows}),
                                    validation=val_rows,truth=z.tolist(),checkpoint_fingerprint=initial,
                                    teacher_absent=True,no_policy_updates=True,new_rollouts=0))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--prepare',action='store_true')
    cli.add_argument('--drawer-only',action='store_true')
    args=cli.parse_args()
    freeze(args.drawer_only) if args.prepare or args.drawer_only else run()
