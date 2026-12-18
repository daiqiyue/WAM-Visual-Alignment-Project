"""Verify held-out same-object point discrimination, grouped by original demonstration."""

import numpy as np

from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v204_local_foreground_alignment.fit import score_fit, weight_by_episode
from .prepare import BASE, read


def margin(packet):
    q,p,n,shift = packet["descriptors"].transpose(1,0,2)
    return q*(p-n), shift*(p-n)


def grid(packet):
    actual,pos,neg = packet["keys"][:,3:].T
    a,p,n = (np.stack(np.divmod(x,14),axis=-1) for x in (actual,pos,neg))
    return np.square(a-n).sum(-1) - np.square(a-p).sum(-1)


def score(values, episodes):
    group = np.unique(episodes)
    means = {k:np.asarray([np.mean(np.where(v[episodes==d]==0,.5,v[episodes==d]>0)) for d in group]) for k,v in values.items()}
    draws = np.random.default_rng(239).integers(0,len(group),(10000,len(group)))
    delta = {}
    for k in ("cosine","spatially_shifted","same_grid_prior"):
        change = means["trained_diagonal"] - means[k]
        delta[k] = dict(mean_pp=float(change.mean()*100), episode_95pp=(np.quantile(change[draws].mean(1),[.025,.975])*100).tolist())
    return dict(episodes=len(group),tile_pairs=len(episodes),positive_rates={k:float(v.mean()) for k,v in means.items()},
                learned_pairs_against_controls=delta)


def run():
    launch = read(BASE/"readout_submission.json")
    slurm_done(launch["job"])
    lock = BASE/"plan.json"
    plan = read(lock)
    proof = BASE/f"GPU_{launch['job']}"/"completed.json"
    evidence = read(proof)
    assert evidence["plan"] == plan["identity_sha256"] == launch["plan"] and evidence["job"] == launch["job"]
    assert evidence["actual_native_reader_checked"] and evidence["weights_unchanged"] and evidence["only_original_clean_rgb"]
    assert evidence["new_rollouts"] == evidence["new_training_updates"] == 0
    packed = {}
    files = {str(proof):sha(proof), str(lock):sha(lock)}
    for split, item in evidence["artifacts"].items():
        assert sha(item["path"]) == item["sha256"]
        with np.load(item["path"],allow_pickle=False) as data:
            packed[split] = dict(data)
        fixed = [[r["episode"],r["previous_frame"],r["current_frame"],t["current"],t["old_positive"],t["old_hard_negative"]]
                 for r in plan["rows"][split] for t in r["tiles"]]
        use = packed[split]
        assert use["descriptors"].shape == (len(fixed),4,64) and np.isfinite(use["descriptors"]).all()
        np.testing.assert_array_equal(use["keys"],fixed)
        np.testing.assert_array_equal(use["episodes"],use["keys"][:,0])
        files[item["path"]] = item["sha256"]
    train,held = (packed[k] for k in ("train","validation"))
    assert not set(train["episodes"]) & set(held["episodes"])
    terms,_ = margin(train)
    weight = weight_by_episode(train["episodes"],np.ones(len(terms)))
    fitted = score_fit(terms,weight)
    terms,shift = margin(held)
    values = dict(cosine=terms.sum(axis=-1),trained_diagonal=terms@fitted,spatially_shifted=shift@fitted,same_grid_prior=grid(held))
    result = score(values,held["episodes"])
    output = BASE/"verified_readout.json"
    if not output.exists():
        write(output,dict(utc=now(),job=launch["job"],metrics=result,coefficient=fitted.tolist(),source_sha256=files,
                          archived_unchanged_frame_observations=True,policy_updates=0,scored_rollouts=0))
    print(output,result,flush=True)


if __name__ == "__main__":
    run()
