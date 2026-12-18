"""Test visual residual information against a strong state-command predictor."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess

import numpy as np

from v33.common import digest, now, sha, write
from v195_clean_action_response import screen as physical
from v197_visual_control_interaction import audit as input_data, model


BASE = Path(__file__).resolve().parent
PLAN = BASE/'plan.json'
FOLDS = 5


def freeze():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not PLAN.exists()
    prior = physical.read(input_data.BASE/'verified.json')
    assert prior['policy_updates']==prior['new_rollouts']==0 and prior['array']=='7207604'
    assert prior['controls']['state_interaction']['moving']['contrast']['state_only']['delta_m']>0
    sources=(Path(__file__), BASE/'AUDIT_CPU.sbatch', input_data.PLAN,input_data.BASE/'verified.json',Path(model.__file__))
    p=dict(utc=now(),only_original_clean=True,episode_folds=FOLDS,
           sources={str(f):sha(f) for f in sources},
           primary='Add visual residual to matched state-command nonlinear capacity, train residual only on out-of-fold state predictions.',
           promotion='Moving upper paired 95% bound below zero against body interaction and no point-estimate static degradation.')
    p['identity_sha256']=digest(p)
    write(PLAN,p)


def ep_groups(epochs):
    unique=np.unique(epochs)
    order=sorted(unique,key=lambda ep:digest(['v199_episode_fold',int(ep)]))
    group={ep:i%FOLDS for i,ep in enumerate(order)}
    return np.asarray([group[ep] for ep in epochs])


def predict(train, test, alternative):
    base=dict(use_visual=False, interaction_source='state')
    body, q=model.designs(train,test,train['actions'],test['actions'],**base)
    _,q_alt=model.designs(train,test,train['actions'],alternative,**base)
    episode=np.asarray([r[0] for r in train['keys']]); folds=ep_groups(episode)
    held=np.zeros_like(train['target']); have=np.zeros(len(episode),dtype=bool)
    for fold in range(FOLDS):
        keep=folds!=fold
        assert not set(episode[keep]) & set(episode[~keep])
        # Compute both the transform and ridge fit using the four allowed folds only.
        left,right=({k:train[k][mask] for k in ('state','visual')} for mask in (keep,~keep))
        fit_body,held_body=model.designs(left,right,train['actions'][keep],train['actions'][~keep],**base)
        fit=model.fit_response(fit_body,train['target'][keep],episode[keep])
        held[~keep]=model.predict(fit,held_body)
        have[~keep]=True
    assert have.all()
    comparator=model.fit_response(body,train['target'],episode)
    state_actual=model.predict(comparator,q)
    state_alt=model.predict(comparator,q_alt)
    left,right=model.designs(train,test,train['actions'],test['actions'],use_visual=True,interaction_source='state')
    _,right_alt=model.designs(train,test,train['actions'],alternative,use_visual=True,interaction_source='state')
    combined=model.fit_response(left,train['target'],episode)
    residual=model.fit_response(train['visual'],train['target']-held,episode)
    residual_test=model.predict(residual,test['visual'])
    preds=dict(state_interaction=state_actual,state_swapped=state_alt,
               joint_visual=model.predict(combined,right),joint_visual_swapped=model.predict(combined,right_alt),
               visual_residual=state_actual+residual_test,visual_residual_swapped=state_alt+residual_test)
    readout=dict(body=[v.tolist() for v in comparator], residual=[v.tolist() for v in residual],
                 latent_training_stats={name:dict(mean=x.mean(axis=0).tolist(),
                     scale=np.maximum(x.std(axis=0),.01).tolist()) for name,x in
                     (('state',train['state']),('commands',model.compact_commands(train['actions'])))})
    return preds, folds, readout


def run(array):
    plan=physical.read(PLAN)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(k)==v for k,v in plan['sources'].items()) and plan['only_original_clean']
    _,train,test,sources=input_data.load_inputs(array)
    donors,_=physical.matching(train,test)
    preds, folds, readout=predict(train,test,train['actions'][donors])
    results={}
    for name in ('joint_visual','visual_residual'):
        results[name]=physical.score(test,dict(actual_actions=preds[name],state_only=preds['state_interaction'],
                                             swapped_train_actions=preds[name+'_swapped']))
    a=results['visual_residual']
    promotion= a['moving']['contrast']['state_only']['episode_bootstrap_95_m'][1]<0 and a['static']['contrast']['state_only']['delta_m']<=0
    out=BASE/'verified.json'
    assert not out.exists()
    write(out,dict(utc=now(),plan=plan['identity_sha256'],job=os.environ.get('SLURM_JOB_ID'),source_array=array,sources=sources,
                    only_original_clean=True,counts_by_fold=np.bincount(folds).tolist(),scores=results,readout=readout,
                    targets=test['target'].tolist(),moving=test['moving'].tolist(),windows=test['keys'],
                    predicted={k:v.tolist() for k,v in preds.items()},residual_eligible=bool(promotion),
                    policy_updates=0,new_rollouts=0))
    print(results,promotion,flush=True)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('--freeze',action='store_true')
    a.add_argument('--array'); args=a.parse_args()
    freeze() if args.freeze else run(args.array)
