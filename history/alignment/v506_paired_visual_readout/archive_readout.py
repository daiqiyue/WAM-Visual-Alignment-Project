"""Evaluate the joint readout using real clean projection Gram matrices."""

from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write

from .probe import BASE, PLAN, read


ARCHIVE = BASE.parent/'v103_action_key_relation/completed.json'
TEMPERATURE = .1
PERMUTATION = np.roll(np.arange(64).reshape(8,8),4,axis=-1).ravel()


def log_softmax(x):
    shifted = x - x.max(axis=-1,keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1,keepdims=True))


def weights(keys):
    logits = (keys/TEMPERATURE).copy()
    np.fill_diagonal(logits,-np.inf)
    return np.exp(log_softmax(logits))


def relation(keys, values):
    transport = weights(keys)
    transport -= transport.mean(axis=0,keepdims=True)
    products = transport @ values
    norms = np.sqrt(np.maximum((products*transport).sum(axis=-1,keepdims=True),0))
    return products / np.maximum(norms,1e-6)


def loss(prediction, target):
    total = 0.
    for s,t in ((prediction,target),(prediction.T,target.T)):
        log_s, log_t = log_softmax(s/TEMPERATURE), log_softmax(t/TEMPERATURE)
        total += (np.exp(log_t)*(log_t-log_s)).sum(axis=-1).mean()
    return float(total/2)


def unit(values):
    center = values-values.mean(axis=0,keepdims=True)
    return center / np.maximum(np.linalg.norm(center,axis=-1,keepdims=True),1e-6)


def fixture():
    rng = np.random.default_rng(506)
    original_keys, original_values = (unit(rng.normal(size=(64,d))) for d in (23,37))
    key_gram = original_keys @ original_keys.T
    value_gram = original_values @ original_values.T
    exact = unit(weights(key_gram) @ original_values) @ original_values.T
    np.testing.assert_allclose(relation(key_gram,value_gram),exact,rtol=0,atol=1e-12)
    aligned = relation(key_gram,value_gram)
    np.testing.assert_allclose(relation(permuted(key_gram),permuted(value_gram)),permuted(aligned),rtol=0,atol=1e-12)


def permuted(gram):
    return gram[np.ix_(PERMUTATION,PERMUTATION)]


def metrics(keys, values, teacher):
    target = relation(teacher,teacher)
    aligned = loss(relation(keys,values),target)
    moved = loss(relation(permuted(keys),permuted(values)),relation(permuted(teacher),permuted(teacher)))
    broken = loss(relation(keys,permuted(values)),target)
    assert abs(moved-aligned) <= 1e-9 and all(np.isfinite(x) for x in (aligned,moved,broken))
    return dict(aligned=aligned,joint_reindex=moved,values_only_shift=broken,delta=broken-aligned)


def main():
    fixture()
    plan, proof = read(PLAN), read(ARCHIVE)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert not proof['training_admitted'] and proof['optimizer_updates']==proof['new_rollouts']==0
    result_path = Path(proof['GPU_result'])
    assert sha(result_path)==proof['GPU_result_sha256']
    source = read(result_path)
    assert source['plan_sha256']==proof['plan_sha256'] and source['trainables_unchanged']
    verified = {row['index']:row for row in source['samples'] if row['split']=='validation'}
    assert len(verified)==len(plan['samples'])==20
    sources = {str(p):sha(p) for p in (Path(__file__),PLAN,ARCHIVE,result_path)}
    rows = []
    for item in plan['samples']:
        record = verified[item['index']]
        assert record['episode_index']==item['spec']['episode_index'] and record['task_index']==item['spec']['task_index']
        assert record['actual_projection_replay_exact'] and record['actual_FM_KV_calls']==16
        path = Path(record['relation_file'])
        assert sha(path)==record['relation_sha256']
        sources[str(path)] = record['relation_sha256']
        with np.load(path,allow_pickle=False) as d:
            teacher, keys, values = (np.asarray(d[k],dtype=np.float64) for k in ('teacher_repeat','k_repeat','v_repeat'))
        assert teacher.shape==(1,2,64,64) and keys.shape==values.shape==(8,1,2,64,64)
        for gram in (teacher,keys,values):
            assert np.isfinite(gram).all() and np.max(np.abs(gram-gram.swapaxes(-1,-2)))<1e-5
        for reader in plan['readers']:
            for index,view in enumerate(('external','wrist')):
                scores = metrics(keys[reader,0,index],values[reader,0,index],teacher[0,index])
                rows.append(dict(window=item['index'],episode=record['episode_index'],reader=reader,view=view,**scores))
    assert len(rows)==160
    groups = {}
    for view in ('external','wrist'):
        group = [r for r in rows if r['view']==view]
        groups[view] = dict(n=len(group),positive=sum(r['delta']>0 for r in group),
                            aligned_mean=float(np.mean([r['aligned'] for r in group])),
                            shifted_mean=float(np.mean([r['values_only_shift'] for r in group])),
                            max_reindex_delta=max(abs(r['joint_reindex']-r['aligned']) for r in group))
    output = BASE/'archived_clean_readout.json'
    assert not output.exists()
    write(output,dict(utc=now(),source='v103 frozen released C0, before any optimization, same held clean windows',
                      sources=sources,rows=rows,groups=groups,new_gpu_seconds=0,optimizer_updates=0,new_rollouts=0,
                      current_same_time_grams=True,actor_action_effect_measured=False))
    print(output,groups,flush=True)


if __name__=='__main__':
    main()
