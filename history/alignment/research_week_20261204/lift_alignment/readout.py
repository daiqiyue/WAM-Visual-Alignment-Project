"""Fit a causal temporal DINOv2 readout of clean target lift."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from v318_original_grasp_events import labels as clean

from ..background_carry_correction.early_visual import OFFSETS, RetryRangeFile
from ..camera_geometry_gate.qualify import ALIGN, read, sha, write
from ..heldout_reporting import grasp_alignment_readout as matched
from . import labels


HERE = Path(__file__).resolve().parent
PLAN = HERE/'readout_lock.json'
ARMS = ('proprio', 'same_image', 'temporal')


def samples(proof_path):
    proof = read(proof_path)
    assert proof['readout_label_coverage_pass'] and proof['lock'] == sha(labels.PLAN)
    assert proof['plus_training_inputs'] == 0
    rows = []
    for path, digest in proof['sources'].items():
        assert sha(Path(path))==digest
        for record in read(Path(path))['rows']:
            for frame in record['frames']:
                assert frame['frame']-frame['past']==labels.PACKET
                rows.append({k:record[k] for k in ('task','episode','split','raw_demo','target','planned_close')} | frame)
    assert len(rows)==sum(p['windows'] for p in proof['summary'].values())
    assert len(rows)==len({(r['episode'],r['frame']) for r in rows})
    return sorted(rows,key=lambda r:(r['task'],r['episode'],r['frame']))


def freeze(label_proof):
    rows = samples(label_proof)
    old = read(matched.EXECUTION)
    sources = {name:h for name,h in old['sources'].items() if Path(name).name in {'model.safetensors','config.json','geometry.py',
               'visual_fit.py','extract.py','range_h5.py','early_visual.py'} or 'v142_projected_grasp' in name}
    assert sources and any(Path(p).name=='model.safetensors' for p in sources)
    files = (Path(__file__), labels.PLAN, clean.PLAN, label_proof, HERE/'READOUT.sbatch', HERE/'SCORE.sbatch', HERE/'protocol.md',
             Path(matched.__file__), ALIGN.parent/'dataset_split_v3.json')
    sources.update({str(p):sha(p) for p in files})
    assert all(sha(Path(p))==h for p,h in sources.items())
    parts = {p:{row['episode'] for row in rows if row['split']==p} for p in ('train','validation')}
    assert not parts['train'] & parts['validation']
    write(PLAN,dict(sources=sources,label_proof=str(label_proof),arms=list(ARMS),rows=len(rows),plus_training_inputs=0,
                    penalty=matched.PENALTY,descriptor='Fixed clean-camera projected DINOv2 features at the seven gripper-local points',
                    equal_packet='Same frame used for both descriptor slots under the current-image control',
                    promote_min_improvement=0.03, bootstrap_seed=61206, bootstrap_draws=12000))


def checked():
    plan=read(PLAN)
    assert plan['arms']==list(ARMS) and plan['plus_training_inputs']==0 and plan['penalty']==matched.PENALTY
    assert all(sha(Path(p))==h for p,h in plan['sources'].items())
    return plan


def sample(grid, anchor, camera_pose, cal):
    from scipy.spatial.transform import Rotation

    from ..local_grasp_likelihood.geometry import project, sample_grid

    points = anchor[:3]+Rotation.from_rotvec(anchor[3:6]).apply(OFFSETS)
    pieces, masks = [], []
    for i,view in enumerate(('external','wrist')):
        uv, visible = project(points,camera_pose,cal,view)
        pieces.append(sample_grid(grid[i],uv,visible).ravel())
        masks.append(visible)
    return np.concatenate(pieces), np.concatenate(masks)


def design(poses,actions,frame,past,close,past_grid,current_grid,cal):
    current,v_now=sample(current_grid,poses[frame],poses[frame],cal)
    previous,v_then=sample(past_grid,poses[past],poses[past],cal)
    spatial,v_spatial=sample(current_grid,poses[past],poses[frame],cal)
    common=np.r_[matched.causal_features(poses,actions,frame),frame-close,v_now,v_then,v_spatial]
    return common, np.r_[current,current-spatial], np.r_[current,current-previous]


def extract(output, shard):
    import h5py

    from ..grasp_offset_transfer.visual_fit import IMAGE_KEYS, Vision, load_calibration, setup, sha_frame

    plan=checked()
    allocation=setup()
    all_rows=samples(Path(plan['label_proof']))
    assert len(all_rows)==plan['rows']
    raw=clean.checked()
    vision,cal=Vision(),load_calibration()
    proofs={}
    for task in range(shard, 10, 2):
        start=perf_counter()
        sample_rows=[r for r in all_rows if r['task']==task]
        grouped=defaultdict(list)
        for row in sample_rows:
            grouped[row['episode']].append(row)
        if not grouped:
            continue
        spec=raw['tasks'][str(task)]
        spec_rows={r['episode']:r for r in spec['records']}
        features, signatures = [], {}
        with RetryRangeFile(spec['url'],byte_limit=512*1024**2) as stream,h5py.File(stream,'r') as archive:
            for episode,rows in grouped.items():
                record=spec_rows[episode]
                assert all(r['raw_demo']==record['raw_demo'] and r['split']==record['split'] for r in rows)
                demo=archive['data'][record['raw_demo']]
                action=demo['actions'][:]
                source=ALIGN.parent/record['source_input']
                assert sha(source)==record['source_input_sha256']
                with np.load(source,allow_pickle=False) as saved:
                    np.testing.assert_array_equal(action[saved['raw_frames']],saved['expert_actions'])
                action=action[1:]
                poses=np.c_[demo['obs/ee_states'][:],demo['obs/gripper_states'][:]][:len(action)]
                required=sorted({row[name] for row in rows for name in ('past','frame')})
                grids={}
                for frame in required:
                    rgb=[np.ascontiguousarray(demo[f'obs/{key}'][frame][::-1,::-1]) for key in IMAGE_KEYS]
                    grids[frame]=vision.grid(rgb)
                    signatures[f'{episode}/{frame}']=sha_frame(np.stack(rgb),poses[frame])
                for row in rows:
                    frame,past=row['frame'],row['past']
                    np.testing.assert_array_equal(poses[frame,:3]-poses[past,:3],row['wrist_delta_m'])
                    assert (action[past:frame,6]>0).all()
                    features.append(design(poses,action,frame,past,row['planned_close'],grids[past],grids[frame],cal[task]))
            traffic=stream.downloaded
        x,y,z=map(np.stack,zip(*features,strict=True))
        assert all(np.isfinite(a).all() for a in (x,y,z)) and len(x)==len(sample_rows)
        target=output/f'task_{task}.npz'
        with target.open('xb') as f:
            np.savez_compressed(f,proprio=x,same_image=y,temporal=z)
        receipt=target.with_suffix('.json')
        write(receipt,dict(lock=sha(PLAN),features=sha(target),rows=sample_rows,rgb_signatures=signatures,
                           download_bytes=traffic,seconds=perf_counter()-start))
        proofs.update({str(target):sha(target),str(receipt):sha(receipt)})
        print('Causal clean lift feature task',task,len(sample_rows),flush=True)
    write(output/f'extraction_{shard}.json',dict(lock=sha(PLAN),shard=shard,sources=proofs,
                                               plus_training_inputs=0,job=allocation['JobId']))


def paired_interval(target,first,second,observations,plan):
    diff=(second>=.5).astype(int)==target
    diff=diff.astype(int)-((first>=.5).astype(int)==target).astype(int)
    task=np.array([r['task'] for r in observations])
    values=[]
    for k in sorted(set(task)):
        mask=task==k
        if len(set(target[mask]))==2:
            values.append(float(matched.weights(observations[mask],target[mask])@diff[mask]))
    if len(values)<3:
        return dict(n_tasks=len(values), confidence_interval=None)
    rng=np.random.default_rng(plan['bootstrap_seed'])
    draws=rng.choice(values,size=(plan['bootstrap_draws'],len(values)),replace=True).mean(axis=1)
    return dict(n_tasks=len(values), equally_weighted_task_gain=float(np.mean(values)), confidence_interval=np.quantile(draws,[.025,.975]).tolist())


def evaluate(output):
    plan=checked()
    sources={}
    for shard in range(2):
        proof=read(output/f'extraction_{shard}.json')
        assert proof['lock']==sha(PLAN) and proof['plus_training_inputs']==0 and proof['shard']==shard
        assert not proof['sources'].keys() & sources.keys()
        sources.update(proof['sources'])
    assert all(sha(Path(p))==h for p,h in sources.items())
    all_rows=samples(Path(plan['label_proof']))
    groups={arm:[] for arm in ARMS}
    for task in range(10):
        rows=[r for r in all_rows if r['task']==task]
        if not rows:
            continue
        path=output/f'task_{task}.npz'
        receipt=read(path.with_suffix('.json'))
        assert receipt['rows']==rows and receipt['features']==sha(path)
        with np.load(path,allow_pickle=False) as f:
            for arm in ARMS:
                groups[arm].append(f[arm])
    arrays={arm:np.concatenate(group) for arm,group in groups.items()}
    data=np.array(all_rows,dtype=object)
    training=np.array([r['split']=='train' for r in all_rows])
    y=np.array([bool(r['lift']) for r in all_rows],dtype=int)
    val,yy=data[~training],y[~training]
    roles=sorted({matched.role(r) for r in data[training]})
    assert set(matched.role(r) for r in val)<=set(roles)
    role=np.array([[matched.role(r)==key for key in roles] for r in data])
    common=np.c_[role,arrays['proprio']]
    fitted, measured, predictions = {}, {}, {}
    weight=matched.weights(data[training],y[training])
    for arm in ARMS:
        x=common if arm=='proprio' else np.c_[common,arrays[arm]]
        fitted[arm]=matched.fit(x[training],y[training],weight)
        predictions[arm]=matched.predict(fitted[arm],x[~training])
        measured[arm]=matched.measure(val,yy,predictions[arm])
    effects={arm:paired_interval(yy,predictions[arm],predictions['temporal'],val,plan) for arm in ARMS[:-1]}
    temporal=measured['temporal']['episode_balanced_accuracy']
    pass_gate=all(temporal-measured[a]['episode_balanced_accuracy']>=plan['promote_min_improvement'] and
                  effects[a]['confidence_interval'] is not None and effects[a]['confidence_interval'][0]>0 for a in ARMS[:-1])
    write(output/'heads.json',dict(roles=roles,heads=fitted,lock=sha(PLAN)))
    write(output/'verified.json',dict(lock=sha(PLAN),input_hashes=sources,metrics=measured,effects=effects,readout_gate=pass_gate,
           validation_rows=[dict(r,probabilities={a:float(predictions[a][i]) for a in ARMS}) for i,r in enumerate(val)],
           train_episodes=len({r['episode'] for r in data[training]}), plus_training_inputs=0,new_policy_rollouts=0))
    print('Temporal lift validation',measured,'paired effects',effects,'passed',pass_gate,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','extract','evaluate'))
    parser.add_argument('--root',type=Path)
    parser.add_argument('--labels',type=Path)
    parser.add_argument('--shard',type=int,choices=(0,1))
    args=parser.parse_args()
    if args.mode=='freeze':
        freeze(args.labels.resolve())
    elif args.mode=='extract':
        extract(args.root.resolve(), args.shard)
    else:
        evaluate(args.root.resolve())
