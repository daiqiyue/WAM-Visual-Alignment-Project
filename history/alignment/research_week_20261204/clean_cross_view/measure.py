"""Cross-view, clean-only representation probe with episode-disjoint validation."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.linalg import solve, svd

from research_week_20261204.clean_action_information.probe import normalized_gram, read, save_csv, sha

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / 'clean_action_information'
N = 924


def examples(plan, samples, episodes, tasks, phases):
    receipt = read(PRIOR / 'CPU_7541608/receipt.json')
    stats = read(plan['statistics'])['franka']['action']
    low, high = np.asarray(stats['min']), np.asarray(stats['max'])
    poses = {}
    labels = {}
    for path, digest in receipt['source_parquet_sha256'].items():
        assert sha(path) == digest
        data = pq.read_table(path, columns=['frame_index', 'episode_index', 'action', 'observation.state'])
        ep = data['episode_index'][0].as_py()
        assert np.all(data['episode_index'].to_numpy() == ep)
        assert np.array_equal(data['frame_index'].to_numpy(), np.arange(len(data)))
        for i in np.flatnonzero(episodes == ep):
            spec = samples[i]['spec']
            t = spec['frame']
            assert spec['split'] == ('train' if i < N else 'validation')
            assert t == int((len(data)-1) * (.25, .5, .75)[phases[i]])
            a = np.array(data['action'][t:t+8].to_pylist(), dtype=np.float32)
            norm = np.where(stats.get('mask', [True]*7), 2*(a-low)/np.maximum(high-low, 1e-6)-1, a)
            labels[i] = norm[:, :6].astype(np.float32)
            poses[i] = data['observation.state'][t].as_py()
    y = np.stack([labels[i] for i in range(len(samples))])
    pose = np.asarray([poses[i] for i in range(len(y))])
    pose = np.stack((np.sin(pose), np.cos(pose)), axis=-1).reshape(len(y), -1)
    sd = pose[:N].std(0)
    pose = (pose-pose[:N].mean(0))/np.where(sd>1e-6, sd, 1)
    ctx = (normalized_gram(np.eye(30)[3*tasks+phases], N) +
           normalized_gram(np.eye(10)[tasks,:,None]*pose[:,None,:], N))/2
    return y, ctx


def transform_views(views, tasks, phases, lock):
    whitened, principal = [], []
    for x in views:
        x = x-x[:N].mean(0)
        _, s, vt = svd(x[:N], full_matrices=False)
        z = x @ vt.T
        ridge = lock['relative_whitening_ridge'] * (s@s) / x.shape[1]
        whitened.append(z/np.sqrt(s**2+ridge))
        principal.append(z[:, :lock['rank']])
    permutation = np.arange(N)
    for t in range(10):
        for p in range(3):
            where = np.flatnonzero((tasks[:N]==t) & (phases[:N]==p))
            order = np.random.default_rng(lock['shuffle_seed']+3*t+p).permutation(where)
            permutation[order] = np.roll(order, 1)
    assert np.all(permutation != np.arange(N))
    transformed = {'independent_pca': principal}
    for mode, order in [('paired_cca', np.arange(N)), ('shuffled_cca', permutation)]:
        left, right = whitened
        u, _, vt = svd(left[:N].T @ right[order], full_matrices=False)
        transformed[mode] = [left @ u[:, :lock['rank']], right @ vt[:lock['rank']].T]
    return transformed


def retrieval(a, b, tasks, phases, episodes):
    # Within-task/phase candidates prevent task identity or demonstration progress from answering.
    centered = [(v-v[:N].mean(0))/np.maximum(v[:N].std(0), 1e-12) for v in (a,b)]
    left, right = [v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12) for v in centered]
    sim = left @ right.T
    rows = []
    for i in range(N,len(tasks)):
        group = N + np.flatnonzero((tasks[N:]==tasks[i]) & (phases[N:]==phases[i]))
        assert len(group)>1 and len(set(episodes[group]))==len(group)
        for side, score in [('external_to_wrist',sim),('wrist_to_external',sim.T)]:
            rows.append(dict(episode=episodes[i],task=tasks[i],phase=phases[i],direction=side,
                             candidates=len(group),correct=int(group[np.argmax(score[i,group])]==i),
                             chance=1/len(group)))
    return rows


def main():
    lock = read(HERE/'plan.json')
    assert all(sha(p)==h for p,h in lock['sources'].items())
    plan = read(PRIOR/'plan.json')
    for p in (plan['statistics'], plan['windows'], plan['readout'], plan['features']):
        assert sha(p)==plan['sources'][p]
    samples = read(plan['windows'])['samples']
    tasks = np.asarray([s['spec']['task_index'] for s in samples])
    episodes = np.asarray([s['spec']['episode_index'] for s in samples])
    phases = np.asarray([r['phase']*(1 if i<N else 2) for i,r in enumerate(samples)])
    assert len(samples)==1066 and len(set(episodes[:N]))==308 and len(set(episodes[N:]))==71
    assert set(episodes[:N]).isdisjoint(episodes[N:])
    y, ctx = examples(plan,samples,episodes,tasks,phases)
    with np.load(plan['features']) as f, np.load(plan['readout']) as fit:
        teacher = f['teacher_mean'].astype(np.float64)
        native = f['native_mean'].transpose(0,2,1,3,4).reshape(len(tasks),2,-1).astype(np.float64)
        views, nv, old = [], [], []
        for v in range(2):
            k = f'view{v}_'
            x = (teacher[:,v]-fit[k+'task_x'][tasks])/fit[k+'x_scale']
            views.append(x)
            nv.append((native[:,v]-fit[k+'task_y'][tasks])/fit[k+'y_scale'])
            old.append(x @ fit[k+'coef'])
    scores = transform_views(views,tasks,phases,lock)
    gram = lambda a: normalized_gram(np.concatenate(a,axis=1),N)
    base = ctx+gram(nv)
    features = {'native':base,'native_ridge':base+gram(old),'native_teacher':base+gram(views)}
    for name, pair in scores.items():
        # Equalized train RMS per view, keeping both sets of coordinates. No fusion at inference.
        pair = [v/np.sqrt(np.square(v[:N]-v[:N].mean(0)).sum()/N) for v in pair]
        features[name] = base+gram(pair)
    center = y[:N].mean(0,dtype=np.float64)
    truth = (y[:N]-center).reshape(N,-1)
    metrics, windows, search = [], [], []
    for name, k in features.items():
        beta = solve(k[:N,:N]+np.eye(N)*plan['ridge'],truth,assume_a='pos')
        pred = (k[N:,:N]@beta).reshape(-1,8,6)+center
        err = np.abs(y[N:]-pred)
        metrics.append(dict(method=name,MAE=err.mean(),translation=err[:,:,:3].mean(),rotation=err[:,:,3:].mean()))
        for ep in sorted(set(episodes[N:])):
            sel = episodes[N:] == ep
            assert sum(sel)==2
            windows.append(dict(method=name,episode=ep,task=tasks[N:][sel][0],MAE=err[sel].mean()))
    historical = {r['probe']:float(r['MAE']) for r in csv.DictReader((HERE.parent/'clean_readout_geometry/actions_CPU_7548201/metrics.csv').open())}
    for row,oldname in zip(metrics[:3],['native','native_ridge','native_input'],strict=True):
        assert abs(row['MAE']-historical[oldname])<1e-12
    for mode in ('paired_cca','shuffled_cca'):
        search.extend(dict(method=mode,**r) for r in retrieval(*scores[mode],tasks,phases,episodes))
    out = HERE/('CPU_'+os.environ['SLURM_JOB_ID'])
    out.mkdir()
    for key,data in [('metrics',metrics),('episodes',windows),('retrieval',search)]:
        save_csv(out/(key+'.csv'),data)
    (out/'completed.json').write_text(json.dumps(dict(plan_sha256=sha(HERE/'plan.json'),n_train=924,n_validation=142,
        validation_episodes=71,original_three_MAE_reproduced=True,policy_updates=0,Plus_inputs=0,
        files={p.name:sha(p) for p in out.glob('*.csv')}),indent=2))
    print(metrics,flush=True)


if __name__=='__main__':
    main()
