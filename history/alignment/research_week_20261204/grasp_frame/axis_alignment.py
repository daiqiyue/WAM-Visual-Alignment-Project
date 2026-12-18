"""Fit and test a clean DINOv2 grasp-axis readout invariant to swapping fingertips."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from . import visual


HERE = Path(__file__).resolve().parent
STORED = HERE/'visual_GPU_7602469'
PROTOCOL = HERE/'axis_alignment_protocol.md'


def axes(points):
    delta = points[:,1] - points[:,0]
    length = np.linalg.norm(delta,axis=1)
    assert np.all(length > 1e-9)
    return delta / length[:,None]


def error(true, predicted):
    dot = np.abs(np.sum(true*predicted,axis=1))
    return np.degrees(np.arccos(np.clip(dot,0,1)))


def projectors(axis):
    return np.einsum('ni,nj->nij',axis,axis)


def principal(output):
    return np.linalg.eigh((output + output.swapaxes(1,2)) * .5)[1][:,:,-1]


def load():
    proof = read(STORED/'verified.json')
    lock = read(visual.LOCK)
    assert proof['lock'] == sha(visual.LOCK) and proof['no_plus_training_inputs']
    assert all(sha(Path(p)) == h for p,h in proof['sources'].items())
    rows, sensors, images = [], [], []
    for task in range(10):
        path = STORED/f'task_{task}.npz'
        assert str(path) in proof['sources']
        receipt = read(path.with_suffix('.json'))
        assert receipt['features'] == proof['sources'][str(path)] and receipt['lock'] == proof['lock']
        rows.extend(receipt['rows'])
        with np.load(path,allow_pickle=False) as data:
            sensors.extend(data['proprio'])
            images.extend(data['appearance'])
    declared = visual.clean_rows(read(Path(lock['label_proof'])))
    assert rows == [r for r in declared if f'{r["task"]}/{r["role"]}' in lock['priors']]
    assert len({r['episode'] for r in rows}) == len(rows)
    return rows,np.asarray(sensors),np.asarray(images),proof,lock


def main():
    rows, sensors, images, source, lock = load()
    train = np.array([r['split'] == 'train' for r in rows])
    training, heldout = ([r for r,is_train in zip(rows,train,strict=True) if is_train == expected]
                         for expected in (True,False))
    assert (len(training),len(heldout)) == (source['train_samples'],source['validation_samples']) == (276,59)
    true = axes(np.asarray([r['points_world_m'] for r in rows]))
    tensor = projectors(true)
    np.testing.assert_array_equal(tensor,projectors(-true))
    groups = defaultdict(list)
    for row,value in zip(training,tensor[train],strict=True):
        groups[visual.role(row)].append(value)
    roles = sorted(groups)
    priors = {key:np.mean(groups[key],axis=0) for key in roles}
    prior = np.stack([priors[visual.role(r)] for r in rows])
    delta = (tensor-prior).reshape(len(rows),9)
    onehot = np.array([[visual.role(r)==k for k in roles] for r in rows])
    common = np.c_[onehot,sensors]
    both = np.c_[common,images]
    permutations = visual.shuffled_order(training,lock['shuffle_seed'])
    assert int(np.count_nonzero(permutations != np.arange(len(training)))) == source['within_role_shuffled']
    designs = dict(pose=(common[train],common[~train]), vision=(both[train],both[~train]),
                   shuffled=(np.c_[common[train],images[train][permutations]],both[~train]))
    assert [r['episode'] for r in heldout] == [r['episode'] for r in source['validation']]
    previous = np.asarray([r['estimates']['visual'] for r in source['validation']])
    predictions = dict(role_mean=principal(prior[~train]),previous_visual_endpoints=axes(previous))
    heads = {}
    for name,(training_inputs,validation_inputs) in designs.items():
        heads[name] = visual.fit(training_inputs,delta[train])
        predicted = visual.infer(heads[name],validation_inputs).reshape(len(heldout),3,3)
        predictions[name] = principal(predicted + prior[~train])
    angular = {name:error(true[~train],estimate) for name,estimate in predictions.items()}
    statistics = {name:dict(mean_unsigned_deg=float(v.mean()),within_25_deg=int(np.count_nonzero(v<=25)))
                  for name,v in angular.items()}
    tasks = np.array([r['task'] for r in heldout])
    unique = np.unique(tasks)
    draws = np.random.default_rng(61207).integers(len(unique),size=(10000,len(unique)))
    comparisons = {}
    for name,values in angular.items():
        if name == 'vision':
            continue
        delta = values-angular['vision']
        task_points = np.array([delta[tasks==t].mean() for t in unique])
        comparisons[name] = dict(mean_deg=float(delta.mean()),wins=int(np.count_nonzero(delta>0)),
            losses=int(np.count_nonzero(delta<0)),task_equal_mean_deg=float(task_points.mean()),
            task_interval_deg=np.quantile(task_points[draws].mean(axis=1),[.025,.975]).tolist())
    passed = (comparisons['pose']['mean_deg'] >= 3 and comparisons['previous_visual_endpoints']['mean_deg'] >= 3
              and comparisons['shuffled']['mean_deg'] > 0 and comparisons['pose']['task_interval_deg'][0] > 0)
    scores = [dict(episode=r['episode'],task=r['task'],role=r['role'],
              degrees={name:float(v[i]) for name,v in angular.items()},
              axes={name:v[i].tolist() for name,v in predictions.items()}) for i,r in enumerate(heldout)]
    sources = {str(p):sha(p) for p in (Path(__file__),PROTOCOL,Path(visual.__file__),visual.LOCK,STORED/'verified.json')}
    destination = HERE/'axis_alignment_verified.json'
    assert not destination.exists()
    weights = HERE/'axis_alignment_heads.json'
    write(weights,dict(protocol=sha(PROTOCOL),roles=roles,priors=[priors[k].tolist() for k in roles],models=heads))
    write(destination,dict(sources=sources,weights=sha(weights),train=len(training),validation=len(heldout),
          statistics=statistics,vision_improvement=comparisons,passes_clean_screen=passed,validation_cases=scores,
          plus_training_inputs=0,new_rollouts=0))
    print(statistics,comparisons,'passes',passed,flush=True)


if __name__ == '__main__':
    main()
