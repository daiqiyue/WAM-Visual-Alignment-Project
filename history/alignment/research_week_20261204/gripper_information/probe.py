"""Read gripper commands from the same clean windows as the continuous-action probe."""
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.linalg import solve
from research_week_20261204.clean_action_information.probe import (
    ROOT, normalized_gram, read, save_csv, sha,
)


HERE = Path(__file__).resolve().parent
TRAIN = 924


def load_data(plan, prior):
    archived = read(plan['continuous_probe_receipt'])['source_parquet_sha256']
    samples = read(prior['windows'])['samples']
    split = read(ROOT/'dataset_split_v3.json')
    info = {r['episode_index']: r for r in split['episodes']}
    task = np.array([r['spec']['task_index'] for r in samples])
    episode = np.array([r['spec']['episode_index'] for r in samples])
    phase = np.array([(1 if i < TRAIN else 2)*int(r['phase']) for i,r in enumerate(samples)])
    assert len(samples) == 1066 and len(set(episode[:TRAIN])) == 308
    assert len(set(episode[TRAIN:])) == 71 and not set(episode[:TRAIN]) & set(episode[TRAIN:])
    records = {}
    for ep in sorted(set(episode)):
        p = ROOT/'phase1/assets'/split['repo_id']/'data/chunk-000'/f'episode_{ep:06d}.parquet'
        assert sha(p) == archived[str(p)]
        tbl = pq.read_table(p,columns=['episode_index','frame_index','observation.state','action'])
        assert (tbl['episode_index'].to_numpy() == ep).all()
        assert np.array_equal(tbl['frame_index'].to_numpy(), np.arange(len(tbl)))
        assert len(tbl) == info[ep]['length']
        for i in np.flatnonzero(episode == ep):
            spec = samples[i]['spec']
            assert spec['split'] == info[ep]['split'] == ('train' if i < TRAIN else 'validation')
            t = spec['frame']
            assert 0 < t <= len(tbl)-8 and t == int((len(tbl)-1)*(.25,.5,.75)[phase[i]])
            g = np.array(tbl['action'][t-1:t+8].to_pylist())[:,-1]
            records[i] = (tbl['observation.state'][t].as_py(),g)
    state = np.array([records[i][0] for i in range(len(samples))])
    commands = np.stack([records[i][1] for i in range(len(samples))])
    levels = np.unique(commands[:TRAIN])
    assert len(levels) == 2 and np.isin(commands,levels).all(), levels
    bits = (commands == levels[1]).astype(float)
    return samples,task,episode,phase,state,bits,levels


def kernels(prior,task,phase,state,previous):
    proprio = np.stack([np.sin(state),np.cos(state)],axis=-1).reshape(len(state),-1)
    sd = proprio[:TRAIN].std(0)
    proprio = (proprio-proprio[:TRAIN].mean(0))/np.where(sd>1e-6,sd,1)
    context = (normalized_gram(np.eye(30)[3*task+phase],TRAIN) +
               normalized_gram(np.eye(10)[task,:,None]*proprio[:,None,:],TRAIN))/2
    context += normalized_gram(previous[:,None],TRAIN)
    with np.load(prior['features']) as features, np.load(prior['readout']) as fit:
        t = features['teacher_mean'].astype(np.float64)
        v = features['native_mean'].transpose(0,2,1,3,4).reshape(len(t),2,-1)
        native,target = [],[]
        for view in range(2):
            k = f'view{view}_'
            x = (t[:,view]-fit[k+'task_x'][task])/fit[k+'x_scale']
            target.append(x@fit[k+'coef'])
            native.append((v[:,view]-fit[k+'task_y'][task])/fit[k+'y_scale'])
        teacher = normalized_gram(np.concatenate(target,axis=1),TRAIN)
        raw = normalized_gram(np.concatenate(native,axis=1),TRAIN)
    order = np.arange(len(previous))
    for t in range(10):
        for ph in range(3):
            idx = np.flatnonzero((task[:TRAIN]==t)&(phase[:TRAIN]==ph))
            perm = np.random.default_rng(prior['shuffle_seed']+3*t+ph).permutation(idx)
            order[perm] = np.roll(perm,1)
    assert np.all(order[:TRAIN]!=np.arange(TRAIN)) and np.array_equal(order[TRAIN:],np.arange(TRAIN,len(order)))
    return {'context':context,'native':context+raw,'teacher':context+teacher,
            'native_teacher':context+raw+teacher,'native_mismatched_teacher':context+raw+teacher[np.ix_(order,order)]}


def main():
    plan = read(HERE/'plan.json')
    assert all(sha(p)==h for p,h in plan['sources'].items())
    prior = read(plan['continuous_probe_plan'])
    assert all(sha(p)==h for p,h in prior['sources'].items())
    samples,task,ep,phase,state,bits,levels = load_data(plan,prior)
    previous = bits[:,0]
    commands = bits[:,1:]
    switches = np.any(commands!=previous[:,None],axis=1)
    y = np.column_stack([commands,switches])
    center = y[:TRAIN].mean(0)
    preds = {'persist':np.column_stack([np.tile(previous[TRAIN:,None],(1,8)),np.zeros(len(y)-TRAIN)])}
    for name,k in kernels(prior,task,phase,state,previous).items():
        coef = solve(k[:TRAIN,:TRAIN]+prior['ridge']*np.eye(TRAIN),y[:TRAIN]-center,assume_a='pos')
        preds[name] = np.clip(center+k[TRAIN:,:TRAIN]@coef,0,1)
    assert list(preds)==plan['probes']
    out = HERE/('CPU_'+os.environ['SLURM_JOB_ID'])
    out.mkdir()
    summary,rows = [],[]
    for name,pred in preds.items():
        errors = (pred-y[TRAIN:])**2
        wrong = (pred[:,:8] >= .5) != commands[TRAIN:]
        is_switch = switches[TRAIN:]
        call = pred[:,-1] >= .5
        summary.append(dict(probe=name,command_Brier=errors[:,:8].mean(),command_errors=int(wrong.sum()),
                            switch_Brier=errors[:,-1].mean(),TP=int((call & is_switch).sum()),
                            FP=int((call & ~is_switch).sum()),FN=int((~call & is_switch).sum()),
                            TN=int((~call & ~is_switch).sum()),
                            wrong_steps_on_switch_windows=int(wrong[is_switch].sum())))
        for i,e in enumerate(ep[TRAIN:]):
            rows.append(dict(probe=name,episode=int(e),task=int(task[TRAIN+i]),frame=samples[TRAIN+i]['spec']['frame'],
                             recorded_switch=int(is_switch[i]),previous=int(previous[TRAIN+i]),
                             switch_score=pred[i,-1],command_Brier=errors[i,:8].mean(),
                             switch_Brier=errors[i,-1],command_errors=int(wrong[i].sum())))
    counts = dict(train_switch_windows=int(switches[:TRAIN].sum()),validation_switch_windows=int(switches[TRAIN:].sum()),
                  validation_episodes_with_switch=len(set(ep[TRAIN:][switches[TRAIN:]])),training_command_levels=levels.tolist())
    assert Counter(ep[TRAIN:]).most_common()[0][1] == 2
    save_csv(out/'metrics.csv',summary)
    save_csv(out/'windows.csv',rows)
    (out/'completed.json').write_text(json.dumps(dict(protocol_sha256=sha(HERE/'plan.json'),counts=counts,
        train_episodes=308,validation_episodes=71,validation_windows=142,policy_updates=0,rollouts=0,
        metrics_sha256=sha(out/'metrics.csv'),windows_sha256=sha(out/'windows.csv')),indent=2))
    print(counts,summary,flush=True)


if __name__=='__main__':
    main()
