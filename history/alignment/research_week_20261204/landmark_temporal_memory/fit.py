"""Use an earlier DINOv2 template to localize the same target later."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

from ..camera_geometry_gate.qualify import read, sha, write
from ..grasp_offset_transfer.visual_fit import load_calibration
from ..late_landmarks import fit as late
from ..local_grasp_likelihood.geometry import predict, project, target_density
from ..residual_goal_readout.extract import SCENE
from ..scene_visual.vision import features


HERE = Path(__file__).resolve().parent
LATE = late.HERE/'fit_CPU_7607368'
ARMS = ('early_anchor', 'late', 'matched', 'unrelated')


def unit(x):
    return x / np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)


def candidates(grid, frame, points, calibration):
    pose = np.asarray(frame['pose'])
    design = features(grid.astype(np.float32),pose,calibration,points)
    visible = np.stack([project(points,pose,calibration,view)[1] for view in ('external','wrist')],axis=1)
    return design,visible


def template(design, visible, posterior):
    vec = np.einsum('nvk,n,nv->vk',unit(design.reshape(len(design),2,-1)),posterior,visible)
    support = np.einsum('n,nv->v',posterior,visible) >= .75
    return unit(vec), support


def cosine(design, visible, reference):
    prototype, support = reference
    active = visible & support[None,:]
    raw = np.einsum('nvk,vk->nv',unit(design.reshape(len(design),2,-1)),prototype)
    return (raw*active).sum(axis=1) / np.maximum(active.sum(axis=1),1)


def collect():
    plan = late.locked()
    proof = read(LATE/'verified.json')
    assert proof['lock'] == sha(late.LOCK) and proof['plus_training_inputs'] == proof['policy_rollouts'] == 0
    assert proof['models_sha256'] == sha(LATE/'models.json')
    late_heads, original, cameras = read(LATE/'models.json'), read(SCENE), load_calibration()
    records = {'train': [], 'validation': []}
    sources = {str(p):sha(p) for p in (late.LOCK,LATE/'verified.json',LATE/'models.json',SCENE)}
    for task in range(10):
        rows,grids,receipt = late.load(task,plan)
        assert proof['sources'][str(receipt)] == sha(receipt)
        sources[str(receipt)] = sha(receipt)
        episodes = defaultdict(dict)
        for i,r in enumerate(rows):
            assert r['task'] == task
            episodes[r['split'],r['episode']][r['stage']] = (r,grids[i])
        for (split,episode), views in episodes.items():
            if not views.keys() >= {'early','partial'}:
                continue
            early, early_grid = views['early']
            later, later_grid = views['partial']
            if early['frame'] >= later['frame']:
                continue
            for original_head in original[str(task)]:
                role = original_head['name']
                if original_head['fixed'] or role not in early['targets'] or role not in later['targets']:
                    continue
                points = np.array(original_head['points'])
                late_head = late_heads[str(task)].get(role,dict(prior=original_head['prior'],learner=original_head['dino']))
                initial, initial_visible = candidates(early_grid,early,points,cameras[task])
                now, now_visible = candidates(later_grid,later,points,cameras[task])
                early_p = predict(initial,np.array(original_head['prior']),original_head['dino'])
                late_p = predict(now,np.array(late_head['prior']),late_head['learner'])
                reference = template(initial,initial_visible,early_p)
                target = np.array(later['targets'][role])
                records[split].append(dict(task=task,episode=episode,role=role,early_frame=early['frame'],
                    late_frame=later['frame'],points=points,prototypes=reference,early_p=early_p,late_p=late_p,
                    current_design=now,current_visible=now_visible,aligned=cosine(now,now_visible,reference),
                    label=target_density(points,target[None])[0],target=target,
                    movement_cm=float(100*np.linalg.norm(target[:2]-np.array(early['targets'][role])[:2]))))
    assert {k:len(v) for k,v in records.items()} == {'train':195,'validation':45}
    assert not ({r['episode'] for r in records['train']} & {r['episode'] for r in records['validation']})
    return records,sources


def optimize(rows):
    log_p = np.log(np.stack([r['late_p'] for r in rows]))
    aligned = np.stack([r['aligned'] for r in rows])
    labels = np.stack([r['label'] for r in rows])

    def objective(weight):
        logits = log_p + weight*aligned
        return float(np.mean(logsumexp(logits,axis=1)-np.sum(logits*labels,axis=1)))

    solver = minimize_scalar(objective,bounds=(0.,16.),method='bounded')
    assert solver.success
    return min((0.,16.,float(solver.x)),key=objective)


def summarize(rows):
    metrics = {}
    for arm in ARMS:
        errors = np.array([r['errors_cm'][arm] for r in rows if arm in r['errors_cm']])
        metrics[arm] = dict(n=len(errors),mean_cm=float(errors.mean()),within_2cm=float((errors<=2).mean()))
    return metrics


def run(out, previous_weight=None):
    pairs,sources = collect()
    train = defaultdict(list)
    for r in pairs['train']:
        train[r['task'],r['role']].append(r)
    weight = optimize(pairs['train'])
    if previous_weight:
        previous = read(previous_weight)
        assert previous['sources'] == sources and previous['plus_training_inputs'] == 0
        np.testing.assert_allclose(weight,previous['weight'],atol=1e-12,rtol=0)
    out.mkdir()
    model = out/'weight.json'
    write(model,dict(weight=weight,sources=sources,train_pairs=len(pairs['train']),plus_training_inputs=0,
                     code=sha(Path(__file__)),protocol=sha(HERE/'protocol.md')))
    results = []
    for r in pairs['validation']:
        pool = sorted(train[r['task'],r['role']],key=lambda item:item['episode'])
        late_p = np.log(r['late_p'])
        posteriors = dict(early_anchor=r['early_p'],late=r['late_p'],matched=softmax(late_p+weight*r['aligned']))
        unrelated_episode = None
        if pool:
            key = f"clean-historical-control-{r['task']}-{r['episode']}-{r['role']}".encode()
            index = int(sha256(key).hexdigest(),16)%len(pool)
            reference = pool[index]
            unrelated_episode = reference['episode']
            assert unrelated_episode != r['episode']
            unmatched = cosine(r['current_design'],r['current_visible'],reference['prototypes'])
            posteriors['unrelated'] = softmax(late_p+weight*unmatched)
        predictions = {a:(p@r['points'])[:2] for a,p in posteriors.items()}
        results.append(dict(task=r['task'],episode=r['episode'],role=r['role'],early_frame=r['early_frame'],
                            late_frame=r['late_frame'],unrelated_episode=unrelated_episode,movement_cm=r['movement_cm'],
                            errors_cm={a:float(100*np.linalg.norm(x-r['target'][:2])) for a,x in predictions.items()}))
    moving = [r for r in results if r['movement_cm']>=.5]
    paired = [r for r in results if r['unrelated_episode'] is not None]
    assert len(paired) == 44
    combined, moved = summarize(results),summarize(moving)
    paired_metrics = summarize(paired)
    error = {a:r['mean_cm'] for a,r in combined.items()}
    control_gain = paired_metrics['unrelated']['mean_cm']-paired_metrics['matched']['mean_cm']
    passed = (error['late']-error['matched']>=.10 and control_gain>=.10 and
              error['matched']-error['early_anchor']<=.10 and moved['matched']['mean_cm']<=moved['late']['mean_cm'])
    write(out/'validation.json',results)
    write(out/'verified.json',dict(weight=weight,model_sha256=sha(model),validation_sha256=sha(out/'validation.json'),
          validation_pairs=len(results),moving_validation_pairs=len(moving),all=combined,moving=moved,unrelated_paired=paired_metrics,
          passed_clean_screen=bool(passed),plus_training_inputs=0,new_policy_rollouts=0))
    print('Clean temporal landmark test',weight,combined,moved,passed,flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--previous-weight',type=Path)
    args = p.parse_args()
    run(args.out,args.previous_weight)
