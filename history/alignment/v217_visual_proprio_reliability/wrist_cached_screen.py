"""Aperture readout on previously bound clean contact-window memory only."""

from collections import Counter
from pathlib import Path

import numpy as np

from v33.common import ROOT,digest,now,sha,write
from .fit import phase_prior,predict,ridge
from .probe import BASE,SPLIT,TILES,read


def spatial_features(data):
    assert data.ndim==3 and data.shape[1:]==(196,64)
    grid = data.astype(np.float64).reshape(len(data),14,14,64)
    cuts = np.cumsum(TILES)[:-1]
    rows = np.split(grid,cuts,axis=1)
    return np.concatenate([p.mean((1,2)) for r in rows for p in np.split(r,cuts,axis=2)],axis=1)


def run():
    home = ROOT/"alignment/v213_bilateral_contact_readout"
    recorded = home/"GPU_7210394"/"completed.json"
    plan_file = home/"plan.json"
    recorded_result,plan = read(recorded),read(plan_file)
    assert recorded_result["plan"]==plan["identity_sha256"]
    assert recorded_result["original_clean_only"] and recorded_result["unchanged_native_model"]
    assert recorded_result["new_rollouts"]==recorded_result["policy_updates"]==0
    demos = {e["episode_index"]:e for e in read(SPLIT)["episodes"]}
    data = {}
    archives = {}
    for name in ("train","validation"):
        entry = recorded_result["assets"][name]
        path = Path(entry["path"])
        assert sha(path)==entry["sha256"] and entry["rows"]==digest(plan["records"][name])
        archives[str(path)] = entry["sha256"]
        records = []
        for row in plan["records"][name]:
            episode = demos[row["episode"]]
            assert episode["split"]==name and episode["task_index"]==row["task"]
            records.append(dict(episode_index=row["episode"],task_index=row["task"],
                                time_fraction=row["frame"]/(episode["length"]-1)))
        with np.load(path,allow_pickle=False) as raw:
            # v213 geometry stores 7 scalar mask summaries, 8 observed
            # proprioception values and a 10-way task indicator, in that order.
            geom = raw["geometry"].astype(np.float64)
            assert geom.shape==(len(records),25)
            assert np.array_equal(np.argmax(geom[:,15:],axis=1),[x["task_index"] for x in records])
            aperture = geom[:,13]-geom[:,14]
            assert np.all((aperture>=-.005)&(aperture<=.15))
            data[name] = (spatial_features(raw["dense"]),aperture,records)
    x,y,tr = data["train"]
    w,z,va = data["validation"]
    assert not {a["episode_index"] for a in tr}&{a["episode_index"] for a in va}
    fit = ridge(x,y,.10)
    decoded = predict(fit,w)
    baseline = predict(ridge(phase_prior(tr),y,.08),phase_prior(va))
    held_episode = np.array([r["episode_index"] for r in va])
    aggregate = {}
    for e in np.unique(held_episode):
        at = held_episode==e
        estimated = float(np.mean(np.abs(decoded[at]-z[at]))*1000)
        reference = float(np.mean(np.abs(baseline[at]-z[at]))*1000)
        aggregate[int(e)] = (estimated,reference)
    values = np.asarray(list(aggregate.values()))
    difference = values[:,0]-values[:,1]
    rng = np.random.default_rng(2171)
    draws = difference[rng.integers(0,len(difference),(10000,len(difference)))].mean(1)
    output = dict(utc=now(),original_clean_only=True,exploratory_contact_window_subset=True,
                  current_wrist_features_from_v184=True,train_frames=len(x),held_frames=len(w),
                  train_episodes=len(Counter(r["episode_index"] for r in tr)),held_episodes=len(aggregate),
                  episode_macro_mae_mm=dict(wrist=float(values[:,0].mean()),task_phase=float(values[:,1].mean())),
                  wrist_minus_task_phase_mm=float(difference.mean()),
                  episode_bootstrap_95_mm=np.quantile(draws,[.025,.975]).tolist(),
                  source_plan_sha256=sha(plan_file),source_receipt_sha256=sha(recorded),archive_hashes=archives,
                  no_evaluation_data=True,model_updates=0,new_rollouts=0)
    dest = BASE/"cached_wrist_aperture_readback.json"
    assert not dest.exists()
    write(dest,output)
    print(output,flush=True)


if __name__=="__main__":
    run()
