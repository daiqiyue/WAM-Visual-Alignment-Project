"""Fit only on original clean episodes and verify held-out physical-state readout."""

import numpy as np

from v33.common import now,sha,write


VIEWS = ("external","wrist")
AXES = {"external":[0,1,2,3], "wrist":[3]}


def ridge(x,y,penalty):
    center = x.mean(0)
    spread = x.std(0).clip(.001)
    q = (x-center)/spread
    bias = y.mean(0)
    coef = np.linalg.solve(q.T@q + len(x)*penalty*np.eye(q.shape[1]),q.T@(y-bias))
    return center,spread,bias,coef


def predict(fit,x):
    center,spread,bias,coef = fit
    return ((x-center)/spread)@coef + bias


def phase_prior(records):
    time = np.array([r["time_fraction"] for r in records])
    task = np.eye(10)[[r["task_index"] for r in records]]
    return np.concatenate((task,task*time[:,None],task*(time**2)[:,None]),axis=1)


def group_folds(records):
    episodes = np.asarray([r["episode_index"] for r in records])
    rng = np.random.default_rng(2170)
    result = np.zeros(len(records),np.int32)
    for pos,ep in enumerate(rng.permutation(np.unique(episodes))):
        result[episodes==ep] = pos%5
    return result


def mismatched(held_records):
    order = np.empty(len(held_records),np.int32)
    episodes = np.array([r["episode_index"] for r in held_records])
    for ep in np.unique(episodes):
        same = np.flatnonzero(episodes==ep)
        assert len(same)==4 and [held_records[i]["quarter"] for i in same]==list(range(4))
        order[same] = np.roll(same,2)
    return order


def fit_and_check(train,held,records,with_predictions=False):
    x,y = train
    w,z = held
    train_records, held_records = (records[k] for k in ("train","validation"))
    assert x.shape[1:]==w.shape[1:] and x.shape[1]==2 and y.shape==(len(x),4) and z.shape==(len(w),4)
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(w).all() and np.isfinite(z).all()
    fold = group_folds(train_records)
    reorder = mismatched(held_records)
    task_phase = predict(ridge(phase_prior(train_records),y,.08),phase_prior(held_records))
    fits, metrics, predictions = {},{},{}
    for view,name in enumerate(VIEWS):
        holdback = np.empty_like(y)
        for j in range(5):
            train_episode = fold!=j
            fit = ridge(x[train_episode,view],y[train_episode],.10)
            holdback[~train_episode] = predict(fit,x[~train_episode,view])
        fit = ridge(x[:,view],y,.10)
        restored = predict(fit,w[:,view])
        stale = predict(fit,w[reorder,view])
        dimensions = AXES[name]
        scale = np.maximum(np.median(np.abs(holdback-y),axis=0),.0005)

        def discrepancy(proposed,actual):
            delta = ((proposed-actual)/scale)[:,dimensions]
            return np.sqrt(np.mean(delta**2,axis=1))

        cutoff = float(np.quantile(discrepancy(holdback,y),.95))
        live = discrepancy(restored,z)
        displaced = discrepancy(stale,z)
        error = np.abs(restored-z)
        nominal = np.abs(task_phase-z)
        incorrect = np.abs(stale-z)
        metrics[name] = dict(used_state_axes=dimensions,train_oof_cutoff=cutoff,train_episode_folds=5,
                             absolute_mae_mm=(error.mean(0)*1000).tolist(),
                             aperture_mae_mm=float(error[:,3].mean()*1000),
                             phase_task_aperture_mae_mm=float(nominal[:,3].mean()*1000),
                             stale_clean_memory_aperture_mae_mm=float(incorrect[:,3].mean()*1000),
                             axis_mae_baseline_mm=(nominal.mean(0)*1000).tolist(),
                             intact_clean_frames_over_cutoff=int((live>cutoff).sum()),
                             stale_memory_frames_over_cutoff=int((displaced>cutoff).sum()),
                             held_frames=len(z),
                             held_tasks={str(task):int(sum(
                                 row["task_index"]==task and live[i]>cutoff for i,row in enumerate(held_records)
                             )) for task in range(10)})
        fits[name] = (*fit,scale,np.array(cutoff,dtype=np.float64))
        if with_predictions:
            predictions[name] = np.column_stack((restored,stale,live,displaced))
    return fits,metrics,predictions


def audit_and_fit(plan,evidence,out):
    raw = []
    for name in ("train","validation"):
        p = evidence[name]["path"]
        assert evidence[name]["samples"]==len(plan["records"][name]) and sha(p)==evidence[name]["sha256"]
        assert evidence[name]["episodes"]==(308 if name=="train" else 71)
        with np.load(p,allow_pickle=False) as data:
            raw.append((data["features"].astype(np.float64),data["state"].astype(np.float64)))
    models,metrics,decoded = fit_and_check(*raw,plan["records"],with_predictions=True)
    path = out/"clean_decoders.npz"
    np.savez_compressed(path,**{
        f"{v}_{key}":x for v,values in models.items()
        for key,x in zip(("center","spread","bias","coef","scale","cutoff"),values,strict=True)
    })
    np.savez_compressed(out/"heldout_predictions.npz",**decoded,state=raw[1][1])
    write(out/"verified_clean_readout.json",dict(
        utc=now(),only_original_clean_images=True,plan=plan["identity_sha256"],train_episodes=308,
        held_episodes=71,targets=plan["targets"],decoder_sha256=sha(path),scores=metrics,
        test_control="replace the action-memory feature by the other temporal half of the same clean episode",
        coupling="per-camera spatial slots come from the shared video model",
        no_policy_update=True,rollouts=0,
    ))
    print(metrics,flush=True)
