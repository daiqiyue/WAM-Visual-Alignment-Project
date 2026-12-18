"""Temper DINOv2 evidence per camera using its frozen clean appearance score."""

from pathlib import Path

import numpy as np
from scipy.special import softmax

from research_week_20261204.local_grasp_likelihood.geometry import predict
from research_week_20261204.scene_retrieval_alignment import full_panel as panel
from research_week_20261204.scene_visual.vision import features
from .appearance import block_distances, pack
from .development import LOCK


HERE = Path(__file__).resolve().parent
AUDIT = HERE/'camera_evidence_clean_audit.json'


def camera_weights(descriptors, params, threshold):
    distances = [block_distances(values, reference, scale)/normalizer
                 for values,(reference,scale,normalizer) in zip(descriptors,params,strict=True)]
    scores = np.max(np.asarray(distances).reshape(2,2),axis=1)
    return scores, threshold/np.maximum(scores,threshold)


def tempered_density(x, prior, model, reliability):
    if np.array_equal(reliability, [1.,1.]):
        return predict(x,prior,model)
    assert x.shape[1] % 2 == 0 and reliability.shape == (2,)
    assert np.isfinite(reliability).all() and np.all((reliability >= 0.) & (reliability <= 1.))
    centered = (x-x.mean(0))/model['scale']
    scale = np.repeat(reliability,x.shape[1]//2)
    return softmax(np.log(prior) + (centered*scale) @ model['weights'])


def estimate(grid, pose, cameras, model, reliability):
    result = []
    for item in model:
        if item['fixed']:
            result.append(item['mean'])
        else:
            positions = np.asarray(item['points'])
            x = features(grid,pose,cameras,positions)
            result.append(tempered_density(x,np.asarray(item['prior']),item['dino'],reliability) @ positions)
    return np.asarray(result)


def audit():
    assert not AUDIT.exists()
    plan = panel.read(LOCK)
    weight_path = Path(plan['weights'])
    weights = panel.read(weight_path)
    source = weight_path.with_name('verified.json')
    auth = panel.read(source)
    assert panel.sha(weight_path) == auth['weights'] == plan['sources'][str(weight_path)]
    assert weights['code'] == panel.sha(HERE/'appearance.py')
    assert not plan['plus_training_inputs'] and not auth['plus_training_inputs']
    assert weights['threshold'] == auth['threshold'] and weights['clean_train'] == 308
    saved = {entry['episode']:entry for entry in auth['validation']}
    result = []
    train_ids = set()
    for path,sha in sorted(auth['sources'].items()):
        assert panel.sha(Path(path)) == sha
        data = panel.read(Path(path))
        t = data['task']
        params = pack(weights['models'][str(t)])
        for r in data['rows']:
            if r['split'] == 'train':
                assert r['episode'] not in train_ids
                train_ids.add(r['episode'])
                continue
            assert r['split'] == 'validation'
            scores, reliability = camera_weights(tuple(map(np.asarray,r['blocks'])),params,weights['threshold'])
            prior = saved[r['episode']]
            assert t == prior['task'] and float(scores.max()) == prior['score']
            assert bool(np.any(reliability < 1.)) == prior['flag']
            result.append(dict(episode=r['episode'],task=t,scores=scores.tolist(),reliability=reliability.tolist()))
    validation_ids = {r['episode'] for r in result}
    assert len(validation_ids) == len(result) == len(saved) == 70
    assert len(train_ids) == 308 and not train_ids & validation_ids
    fixture = np.arange(52,dtype=float).reshape(13,4)/10.
    prior = np.linspace(1.,2.,num=len(fixture))
    prior /= prior.sum()
    coef = dict(scale=[1.,1.,1.,1.],weights=[.1,-.2,.3,-.4])
    np.testing.assert_array_equal(tempered_density(fixture,prior,coef,np.ones(2)),predict(fixture,prior,coef))
    np.testing.assert_allclose(tempered_density(fixture,prior,coef,np.zeros(2)),prior,rtol=0,atol=1e-16)
    muted = dict(coef,weights=[0.,0.,.3,-.4])
    np.testing.assert_allclose(tempered_density(fixture,prior,coef,np.asarray([0.,1.])),predict(fixture,prior,muted),rtol=0,atol=1e-16)
    changes = [q for q in result if min(q['reliability']) < 1.]
    all_paths = (Path(__file__), LOCK, weight_path, source, HERE/'camera_evidence_protocol.md')
    panel.write(AUDIT,dict(train_episodes=308,validation_episodes=70,threshold=weights['threshold'],
                           attenuated_clean_starts=len(changes),raw_rollouts=0,plus_training_inputs=0,
                           sources={str(p):panel.sha(p) for p in all_paths},views=['external','wrist'],rows=result))
    print(f'70 held-out clean starts; {len(changes)} altered by camera reliability; original appearance scores matched',flush=True)
    print(changes,flush=True)


if __name__ == '__main__':
    audit()
