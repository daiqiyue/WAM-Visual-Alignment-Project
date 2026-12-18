"""Refit the clean relative-depth readout independently within each camera."""

import numpy as np

from v33.common import now, sha, write
from v204_local_foreground_alignment import data, fit
from v227_clean_metric_geometry import depth
from v227_clean_metric_geometry.recovery import depth_readout as readout
from v228_action_metric_depth.qualify import BASE


def for_view(part, id):
    choose = part["camera"] == id
    return {k:v[choose] for k,v in part.items() if k!="windows"}


def fitted_predictions(train, held):
    wt = fit.weight_by_episode(train["episode"],np.ones(len(train["target"])))
    return {
        name: readout.design(held,name) @ readout.coefficient(readout.design(train,name),train["target"],wt)
        for name in ("geometry","visual","shifted")
    }


def run():
    original_file = readout.BASE/"depth_readout_verified.json"
    original = depth.read(original_file)
    contract = depth.read(readout.CONTRACT)
    assert original["contract"] == contract["identity_sha256"]
    assert all(sha(p) == h for p,h in contract["source_sha256"].items())
    labels = readout.verified_depth(contract)
    visual, proof = data.checked(), depth.read(readout.VISUAL_PROOF)
    train, val = (readout.partition(visual,proof,labels,s,i) for i,s in enumerate(readout.PARTITIONS))
    assert not set(train["episode"]) & set(val["episode"])
    result = {}
    for id, view in enumerate(("external","wrist")):
        fit_data, held = for_view(train,id), for_view(val,id)
        combined = fitted_predictions(train,held)
        single = fitted_predictions(fit_data,held)
        keep = np.ones(len(held["target"]),dtype=bool)
        old_mae = original["heldout"][view]["mae"]["scores"]
        for key in combined:
            score = readout.scores(held,combined,keep,"mae")["scores"][key]
            assert abs(score - old_mae[key]) < 1e-10
        single_mae = readout.scores(held,single,keep,"mae")
        single_sign = readout.scores(held,single,keep & held["valid_sign"],"sign")
        delta = abs(held["target"]-combined["visual"])-abs(held["target"]-single["visual"])
        eps = np.unique(held["episode"])
        by_episode = np.asarray([delta[held["episode"]==e].mean() for e in eps])
        draws = np.random.default_rng(228).integers(0,len(eps),size=(10000,len(eps)))
        result[view] = dict(train_episodes=len(np.unique(fit_data["episode"])),train_pairs=len(fit_data["target"]),
                            single_view_mae=single_mae,single_view_sign=single_sign,
                            visual_mae_gain_vs_joint=dict(mean=float(by_episode.mean()),
                                episode95=np.quantile(by_episode[draws].mean(axis=1),[.025,.975]).tolist()))
    destination = BASE/"verified_view_isolation.json"
    assert not destination.exists()
    write(destination,dict(utc=now(),analysis="post-hoc camera-only refit on fixed clean splits",original_clean_only=True,
                           original_readout_sha256=sha(original_file),result=result,policy_updates=0,scored_rollouts=0))
    for view, outcome in result.items():
        print(view,"MAE",outcome["single_view_mae"]["scores"],"SIGN",outcome["single_view_sign"]["scores"],
              "GAIN_VS_JOINT",outcome["visual_mae_gain_vs_joint"],flush=True)


if __name__ == "__main__":
    run()
