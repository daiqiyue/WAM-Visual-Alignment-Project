"""Measure whether temporal features improve clean vertical-motion readout."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..heldout_reporting.grasp_alignment_readout import role
from .readout import ARMS, PLAN as READOUT, samples


HERE = Path(__file__).resolve().parent
LOCK = HERE/'motion_lock.json'
PENALTY = 0.1
SHIFTS = 12000
SEED = 61207


def freeze():
    paths = (READOUT, Path(__file__), HERE/'MOTION.sbatch')
    write(LOCK, dict(sources={str(p):sha(p) for p in paths}, dataset='Same fixed original clean lift windows',
                     target='Registered target object upward displacement in cm after removing observed wrist displacement',
                     inputs=['rigid_motion_reference', *ARMS], ridge=PENALTY, bootstrap_shifts=SHIFTS, seed=SEED,
                     comparisons='Descriptive by held-out episode and paired by task. Secondary to the preregistered classifier.',
                     plus_training_inputs=0))


def weights(episodes):
    counts=Counter(episodes)
    return np.array([1/(len(counts)*counts[e]) for e in episodes])


def fit(features, target, weight):
    center=weight @ features
    scale=np.sqrt(weight @ np.square(features-center))
    scale[scale<1e-6]=1.0
    residual_center=float(weight @ target)
    mapped=(features-center)/scale
    design=mapped*np.sqrt(weight)[:,None]
    marks=(target-residual_center)*np.sqrt(weight)
    matrix=design.T@design+PENALTY*np.eye(design.shape[1])
    slope=np.linalg.solve(matrix,design.T@marks)
    assert np.max(np.abs(matrix@slope-design.T@marks))<1e-9
    return dict(center=center.tolist(), scale=scale.tolist(), intercept=residual_center, slope=slope.tolist())


def predict(model, design):
    return (design-model['center'])/model['scale'] @ model['slope']+model['intercept']


def score(folder):
    protocol=read(LOCK)
    assert all(sha(Path(p))==h for p,h in protocol['sources'].items())
    readout=read(READOUT)
    proof=read(folder/'verified.json')
    assert proof['lock']==sha(READOUT) and proof['plus_training_inputs']==0
    assert all(sha(Path(p))==h for p,h in proof['input_hashes'].items())
    rows=np.array(samples(Path(readout['label_proof'])),dtype=object)
    episodes=np.array([r['episode'] for r in rows])
    train=np.array([r['split']=='train' for r in rows])
    wrist=100*np.array([r['wrist_delta_m'][2] for r in rows])
    pure=100*np.array([r['object_delta_m'][2] for r in rows])
    target=pure-wrist
    weight=weights(episodes[train])
    arrays={arm:[] for arm in ARMS}
    for task in sorted({r['task'] for r in rows}):
        f=folder/f'task_{task}.npz'
        with np.load(f,allow_pickle=False) as pack:
            for arm in ARMS:
                arrays[arm].append(pack[arm])
    arrays={arm:np.concatenate(parts,axis=0) for arm,parts in arrays.items()}
    roles=sorted({role(r) for r in rows[train]})
    common=np.c_[[[role(r)==key for key in roles] for r in rows], arrays['proprio']]
    predictions={'rigid_motion_reference': wrist[~train]}
    heads={}
    for arm in ARMS:
        x=common if arm=='proprio' else np.c_[common,arrays[arm]]
        model=fit(x[train],target[train],weight)
        heads[arm]=model
        predictions[arm]=wrist[~train]+predict(model,x[~train])
    y=pure[~train]
    v=rows[~train]
    validation_weights=weights(episodes[~train])
    negative=np.array([not r['lift'] for r in v])
    errors={arm:np.abs(p-y) for arm,p in predictions.items()}
    metrics={arm:dict(episode_weighted_mae_cm=float(validation_weights@err), negative_windows_mae_cm=float(err[negative].mean()))
             for arm,err in errors.items()}
    compared={}
    task_ids=np.array([r['task'] for r in v])
    for arm in ('rigid_motion_reference','proprio','same_image'):
        gain=errors[arm]-errors['temporal']
        per_task=[]
        for k in sorted(set(task_ids)):
            use=task_ids==k
            per_task.append(float(weights(episodes[~train][use])@gain[use]))
        rng=np.random.default_rng(SEED)
        draws=rng.choice(per_task,size=(SHIFTS,len(per_task)),replace=True).mean(axis=1)
        compared[arm]=dict(mean_improvement_cm=float(np.mean(per_task)),confidence_interval_cm=np.quantile(draws,[.025,.975]).tolist())
    write(folder/'motion_heads.json',dict(lock=sha(LOCK),roles=roles,heads=heads))
    write(folder/'motion_verified.json',dict(lock=sha(LOCK),classifier_source=sha(folder/'verified.json'),metrics=metrics,
                     plus_training_inputs=0, new_policy_rollouts=0, paired_improvement=compared,
                     validation=[{**r,'predicted_upward_cm': {arm:float(pred[i]) for arm,pred in predictions.items()}}
                                 for i,r in enumerate(v)]))
    print('Independent clean vertical motion',metrics,compared,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','score'))
    parser.add_argument('--root',type=Path)
    args=parser.parse_args()
    if args.mode=='freeze':
        freeze()
    else:
        score(args.root.resolve())
