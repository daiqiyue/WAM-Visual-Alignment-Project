"""Independently score recorded attention on the fixed object pairs."""

from collections import defaultdict
import sys

import numpy as np

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import read, slurm_done

from .probe import BASE, checked, support


def verify(job):
    slurm_done(job)
    p=checked();out=BASE/f'GPU_{job}';receipt=out/'completed.json';r=read(receipt)
    assert r['job']==job and r['plan']==p['identity_sha256'] and r['policy_weights_unchanged']
    assert r['policy_updates']==r['new_rollouts']==0 and r['validation_objects_used_only_after_forward']
    assert [v['window'] for v in r['gradients']]==p['gradients']
    assert all(v['current_wrist_direct'] and min(v['video_lora_norm'],v['query_lora_norm'])>0 for v in r['gradients'])
    source=out/'wrist_attention.npy';assert sha(source)==r['map_sha256']
    maps=np.load(source,allow_pickle=False)
    rows=read(p['labels'])['rows']['validation'];assert len(rows)==107 and maps.shape==(len(rows),4,196)
    assert digest([v['window'] for v in rows])==r['validation_hash']
    assert np.isfinite(maps).all() and np.allclose(maps.sum(axis=-1),1,atol=2e-6,rtol=0)
    actual=[];results=[];episodes=defaultdict(list)
    for i,row in enumerate(rows):
        found=int(row['second_moves']);sites=support(row)
        current=np.stack([maps[i][:,cells].sum(-1) for cells in sites])
        scores=np.asarray([current[found],current[1-found]])
        assert (scores>0).all()
        episodes[row['window']['episode_index']].append(i)
        actual.append(scores)
        results.append(dict(window=row['window'],active=row['objects'][found]['name'],
            alternative=row['objects'][1-found]['name'],active_mass=scores[0].tolist(),stable_mass=scores[1].tolist()))
    actual=np.stack(actual)
    decisions=(actual[:,0]>actual[:,1]).astype(float)+.5*(actual[:,0]==actual[:,1])
    ep_rank=np.stack([decisions[indices].mean(axis=0) for indices in episodes.values()])
    ep_mass=np.stack([actual[indices].mean(axis=0) for indices in episodes.values()])
    winner_first=ep_rank[:,0]
    rng=np.random.default_rng(189);parts=rng.integers(0,len(episodes),(5000,len(episodes)))
    confidence=np.quantile(winner_first[parts].mean(axis=1),[.025,.975]).tolist()
    summary=dict(utc=now(),job=job,source_sha256=sha(receipt),original_clean_only=True,windows=len(rows),episodes=len(episodes),
        first_step_moving_above_static=float(winner_first.mean()),first_step_paired_episode_95=confidence,
        accuracy_per_sampling_step=ep_rank.mean(axis=0).tolist(),mass_by_active_stable_and_sampling_step=ep_mass.mean(axis=0).tolist(),
        equal_support_uniform_rank=.5,direct_current_wrist=True,
        gradients={k:[min(v[k] for v in r['gradients']),max(v[k] for v in r['gradients'])] for k in ('video_lora_norm','query_lora_norm')},
        rows=results,policy_updates=0,new_rollouts=0)
    dest=BASE/'verified.json';assert not dest.exists();write(dest,summary)
    print({k:v for k,v in summary.items() if k!='rows'},flush=True)


if __name__=='__main__':verify(sys.argv[1])
