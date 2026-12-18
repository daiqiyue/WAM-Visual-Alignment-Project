"""Qualify a world-axis height loss at the actual native action reader."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v227_clean_metric_geometry import depth
from v228_action_metric_depth import qualify as shared
from v230_gravity_height_readout import screen


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"


def cached_samples(archive, labels, training, admitted, coefficient, dimension):
    by_window = {}
    for row in archive["rows"]["train"]:
        w = row["window"]
        if "1" in row["pairs"]:
            by_window[w["episode_index"],w["frame"]] = (w,row["pairs"]["1"])
    cursor = 0
    results = defaultdict(list)
    for row in admitted:
        ep,frame = row["episode"],row["frame"]
        window, pairs = by_window[ep,frame]
        split, task, z = labels[ep,frame,"wrist_image"]
        assert split=="train" and task==row["task"]==window["task_index"]
        accepted = [[a,b] for a,b,_ in pairs if np.isfinite(z[[a,b]]).all()]
        assert len(accepted)==row["pairs"]
        examples = []
        for pair in accepted:
            assert training["episode"][cursor]==ep
            value = float(training["target"][cursor])
            if abs(value)>=screen.HEIGHT_DECISION:
                examples.append(dict(pair=pair,target=value,
                   geo=float(training["geometry"][cursor]@coefficient[:-dimension]),
                   visual=training["visual"][cursor].tolist()))
            cursor += 1
        if len(examples)>=2:
            results[task].append(dict(window=window,view=1,rows=examples))
    assert cursor==len(training["target"])
    return [min(rows,key=lambda r:digest([231,r["window"]])) for _,rows in sorted(results.items())]


def prepare():
    from v124_future_noise_medoid import screen as native
    from v166_clean_object_motion_readout.probe import slurm_done
    from v204_local_foreground_alignment import data,fit
    from v227_clean_metric_geometry.recovery import depth_readout as reader

    assert not PLAN.exists()
    submission = depth.read(screen.BASE/"submission.json")
    slurm_done(submission["job"])
    actual = screen.BASE/"verified.json"
    result = depth.read(actual)
    geometry = depth.read(screen.BASE/"plan.json")
    assert result["plan"]==geometry["identity_sha256"] and result["original_clean_only"]
    assert all(sha(p)==h for p,h in geometry["source_sha256"].items())
    improvement = result["comparison"]["mae"]["visual_gain"]
    assert improvement["geometry"]["episode95"][0]>0 and improvement["shifted"]["episode95"][0]>0
    contract,signed = depth.read(reader.CONTRACT),depth.read(reader.PLAN)
    labels = reader.verified_depth(contract)
    archive, archive_proof = data.checked(), depth.read(reader.VISUAL_PROOF)
    rig = depth.read(screen.CALIBRATION)["camera_calibration"]
    table = {depth.row_key(r):screen.wrist_indices(r["work_surface"])
             for rows in depth.read(screen.SURFACES)["eligible_masks"].values() for r in rows if r["view"]=="wrist_image"}
    episodes = {r["episode_index"]:r for r in depth.read(screen.DATASET)["episodes"]}
    records = {c["replay"]["episode"]:c["replay"]
               for shard in signed["shards"] for task in shard for c in task["cases"]}
    training,held = (screen.fit_split(s,records,archive,archive_proof,labels,table,rig,episodes)
                     for s in ("train","validation"))
    x,y = training[0],held[0]
    assert not set(x["episode"]) & set(y["episode"]) and training[1]==result["coverage"]["train"]
    weight = fit.weight_by_episode(x["episode"],np.ones(len(x["target"])))
    coef = reader.coefficient(reader.design(x,"visual"),x["target"],weight)
    pred = reader.design(y,"visual")@coef
    actual_mae = np.mean([abs(pred-y["target"])[y["episode"]==e].mean() for e in np.unique(y["episode"])])
    assert abs(actual_mae-result["comparison"]["mae"]["scores"]["visual"])<1e-10
    examples = cached_samples(archive,labels,x,training[2],coef,data.DIM)
    assert sorted(r["window"]["task_index"] for r in examples)==list(range(10))
    initial = native.checked()
    assert initial["checkpoint_sha256"]==archive["checkpoint_sha256"]
    files = (Path(__file__),BASE/"PREP_CPU.sbatch",BASE/"PROBE_GPU.sbatch",actual,screen.BASE/"plan.json",
             Path(screen.__file__),data.PLAN,reader.VISUAL_PROOF,shared.BASE/"verified_gradient_7217995.json",
             Path(shared.__file__),reader.PLAN,reader.CONTRACT,reader.BASE/"verified.json",native.PLAN)
    plan = dict(utc=now(),original_clean_only=True,checkpoint_sha256=initial["checkpoint_sha256"],step=initial["step"],
                train_examples=examples,visual_weights=coef[-data.DIM:].tolist(),
                height_teacher_units="world metres",huber_transition_metres=.02,actual_heldout_mae_metres=float(actual_mae),
                no_teacher_or_height_in_inference=True,policy_updates=0,source_sha256={str(p):sha(p) for p in files})
    plan["identity_sha256"]=digest(plan)
    write(PLAN,plan)
    print("PHYSICAL_HEIGHT_GRADIENT_PLAN",len(examples),plan["identity_sha256"],flush=True)


def height_loss(memory,projection,view,pairs,geometry,weights,targets):
    import torch.nn.functional as F

    assert view==1
    grid = shared.features(memory,projection)[view]
    return F.smooth_l1_loss(geometry+(grid[pairs[:,0]]-grid[pairs[:,1]])@weights,targets,beta=.02)


def probe():
    with patch.multiple(shared,BASE=BASE,PLAN=PLAN,auxiliary=height_loss):
        shared.run()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","probe"))
    {"prepare":prepare,"probe":probe}[parser.parse_args().stage]()
