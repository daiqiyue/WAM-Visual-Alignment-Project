"""Fit the selector on clean training windows and verify held-out outcomes."""

import subprocess
import sys

import numpy as np

from v33.common import now, sha, write

from .experiment import BASE, checked, read
from .selection import ARMS, eligible, errors, features, fit, medoid, predict


def load_draws(array, plan):
    terminal = subprocess.check_output(['sacct','-X','-j',array,'-n','-P','-o',
                                         'JobIDRaw,JobID,State,ExitCode'],text=True)
    jobs = {}
    for line in terminal.splitlines():
        raw, job, state, exit_code = line.split('|')
        prefix, sep, index = job.partition('_')
        if prefix == array and sep and index.isdecimal():
            assert state == 'COMPLETED' and exit_code == '0:0'
            jobs[int(index)] = raw
    assert set(jobs)==set(range(len(ARMS))), terminal
    by_split = {key:[] for key in plan['phases']}
    source_hashes = {}
    for index,name in enumerate(ARMS):
        source = BASE/f'GPU_{jobs[index]}_{name}'/'completed.json'
        report = read(source)
        assert (report['job'],report['arm'],report['plan']) == (jobs[index],name,plan['identity_sha256'])
        assert report['checkpoint']==plan['models'][name]['receipt']['sha256']
        assert report['weights_unchanged'] and report['first_clean_action_exact'] and report['policy_updates']==report['new_rollouts']==0
        source_hashes[str(source)] = sha(source)
        start = source.with_name('initial_readback.json')
        initial = read(start)
        assert initial['checkpoint']==report['checkpoint'] and initial['named_weight_digest']==plan['models'][name]['fingerprint']
        assert initial['all_parameters_frozen'] and initial['global_rng_unchanged'] and initial['first_clean_action_exact']
        source_hashes[str(start)] = sha(start)
        for split,samples in plan['phases'].items():
            receipt=report['fixed_clean_draws'][split]
            assert sha(receipt['path'])==receipt['sha256']
            with np.load(receipt['path'],allow_pickle=False) as raw:
                record={k:raw[k] for k in raw.files}
            assert record['ids'].tolist()==[f"episode{r['episode_index']}:frame{r['frame']}" for r in samples]
            assert receipt['windows']==len(samples)
            assert record['commands'].shape==(len(samples),2,8,7) and np.isfinite(record['commands']).all()
            by_split[split].append(record)
    data={}
    for split,draws in by_split.items():
        anchor=draws[0]
        for arm in draws[1:]:
            assert all(np.array_equal(arm[k],anchor[k]) for k in ('ids','states','targets','masks'))
        data[split]=dict(anchor,commands=np.stack([d['commands'] for d in draws],axis=1))
    return data,source_hashes


def compute(plan,data):
    measures={}
    for split,rows in plan['phases'].items():
        part=data[split]
        blocks=part['commands']
        allowed=eligible(blocks)
        task,frames=(np.asarray([r[name] for r in rows]) for name in ('task_index','frame'))
        x=features(blocks,part['states'],task,frames)
        full,early=errors(blocks,part['targets'],part['masks'])
        measures[split]=(x,allowed,full,early)
    x,allowed,full,early=measures['train']
    fitted=fit(x,(full+early)/2,allowed)
    x,allowed,full,early=measures['validation']
    blocks=data['validation']['commands']
    ids=np.arange(len(blocks))
    choices={name:np.full(len(blocks),index) for index,name in enumerate(ARMS)}
    choices['medoid']=medoid(blocks,allowed)
    choices['selector']=predict(x,allowed,fitted)
    choices['clean_expert_oracle_not_deployable']=np.argmin(np.where(allowed,(early+full)/2,np.inf),axis=1)
    assert all(allowed[ids,choices[name]].all() for name in ('selector','medoid','clean_expert_oracle_not_deployable'))
    by_arm={}
    for name,opt in choices.items():
        by_arm[name]=dict(full=float(full[ids,opt].mean()),first_four=float(early[ids,opt].mean()),
                          choices={arm:int((opt==k).sum()) for k,arm in enumerate(ARMS)},
                          different_gripper_blocks=int((~allowed[ids,opt]).sum()))
    comparator=(*ARMS,'medoid')
    margin=plan['clean_continuous_margin']
    qualified=all(by_arm['selector'][k] <= margin*min(by_arm[arm][k] for arm in comparator) for k in ('full','first_four'))
    episode=np.asarray([r['episode_index'] for r in plan['phases']['validation']])
    by_episode=[]
    for eid in np.unique(episode):
        use=episode==eid
        by_episode.append([float((score[ids,choices['selector']]-score[ids,choices['native']])[use].mean()) for score in (full,early)])
    draws=np.random.default_rng(194001).integers(0,len(by_episode),size=(10000,len(by_episode)))
    interval=np.quantile(np.asarray(by_episode)[draws].mean(axis=1),[.025,.975],axis=0).T.tolist()
    return dict(fitted=fitted,validation=by_arm,qualified=qualified,
                by_episode_bootstrap_selector_minus_native=dict(zip(('full','first_four'),interval,strict=True)),
                candidates_eligible={n:int(allowed[:,i].sum()) for i,n in enumerate(ARMS)},
                heldout_rows=[dict(window=r,choice={arm:ARMS[opt[i]] for arm,opt in choices.items()})
                              for i,r in enumerate(plan['phases']['validation'])])


def main(array):
    plan=checked()
    data,sources=load_draws(array,plan)
    output = BASE/'verified_clean.json'
    assert not output.exists()
    result = compute(plan,data)
    write(output,dict(utc=now(),array=array,plan=plan['identity_sha256'],sources=sources,
                      training_only_original_clean=True,policy_updates=0,new_rollouts=0,**result))
    print(result['validation'],result['qualified'],flush=True)


if __name__=='__main__':
    main(sys.argv[1])
