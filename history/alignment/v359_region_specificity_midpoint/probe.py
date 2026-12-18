"""Measure the target-region interaction after 2,500 clean updates."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v333_dinov3_spatial_edges import experiment as dinov3
from v346_target_neighborhood_alignment import probe as masks, regions
from v347_target_neighborhood_dinov3 import contrast as global_probe
from v348_target_vs_displaced import schedule


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
REGIONAL = BASE.parent/"v351_region_array_recovery"
MATCHED = REGIONAL/"verified_paired_midpoint_12500.json"
GLOBAL = global_probe.BASE/"GPU_7234318/completed.json"
ARMS = schedule.ARMS
JOBS = ("7234594", "7234598")


def freeze():
    slurm_done("7234319")
    old = read(global_probe.PLAN)
    assert old["identity_sha256"] == digest({k:v for k,v in old.items() if k != "identity_sha256"})
    proof_path = global_probe.BASE/"verified.json"
    proof = read(proof_path)
    assert proof["plan"] == old["identity_sha256"] and proof["source_sha256"] == sha(GLOBAL)
    assert proof["original_clean_only"] and old["teacher"] == "DINOv3"
    assert old["source_sha256"][str(masks.COVERAGE)] == sha(masks.COVERAGE)
    held = [{"index":i, **record} for i,record in enumerate(old["locked_clean_windows"])
            if record["window"]["split"] == "validation"]
    assert len(held) == 78 and len({r["window"]["episode_index"] for r in held}) == 48
    evidence = read(MATCHED)
    assert evidence["updates_each"] == 2500 and evidence["original_clean_only"]
    assert all(sha(f)==h for f,h in evidence["sources"].items())
    files = [Path(__file__),BASE/"GPU.sbatch",BASE/"CPU.sbatch",global_probe.PLAN,proof_path,GLOBAL,
             masks.COVERAGE,Path(regions.__file__),MATCHED,Path(dinov3.__file__),
             dinov3.probe.DINO3/"model.safetensors", dinov3.probe.DINO3/"config.json"]
    points = {}
    for label,job in zip(ARMS,JOBS,strict=True):
        original = schedule.PLANS/f"{label}.json"
        q = read(original)
        assert q["identity_sha256"] == digest({k:v for k,v in q.items() if k != "identity_sha256"})
        assert q["checkpoint"] == old["start_checkpoint"] and q["original_clean_only"]
        path = REGIONAL/label/f"GPU_{job}_full/checkpoint_12500_receipt.json"
        receipt = read(path)
        assert sha(receipt["path"]) == receipt["sha256"] and receipt["exact_training_resume_available"]
        files.extend((original,path))
        points[label] = dict(plan=str(original),checkpoint=receipt,step=12500)
    p = dict(utc=now(),held=held,points=points,held_episodes=48,original_clean_only=True,policy_updates=0,
             global_probe_plan=old["identity_sha256"],region_order=list(ARMS),camera_order=list(masks.VIEWS),
             source_sha256={str(f):sha(f) for f in files})
    p["identity_sha256"] = digest(p)
    assert not PLAN.exists()
    write(PLAN,p)
    print("MATCHED_REGION_READOUT",len(held),p["held_episodes"],flush=True)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k != "identity_sha256"})
    assert all(sha(f)==h for f,h in p["source_sha256"].items())
    return p


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    directory = BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"
    directory.mkdir()
    runtime = screen.restore(directory/"runtime",screen.checked())
    teacher = dinov3.teacher()
    data = Windows("validation")
    with np.load(masks.COVERAGE,allow_pickle=False) as source:
        cover = source["coverage"]
    results = {}
    for label in ARMS:
        spec = p["points"][label]
        assert load(spec["checkpoint"],runtime,read(spec["plan"]))["step"] == spec["step"]
        fixed = fingerprint(runtime.model)
        runtime.model.eval()
        outcomes = []
        with torch.no_grad():
            for i,entry in enumerate(p["held"]):
                idx,w = entry["index"],entry["window"]
                item = data.at(w)
                assert item["split"] == "validation" and item["current_index"] == w["frame"]
                current = item["current"]
                features,meta = runtime.action_conditioning_pass(current,168000+idx)
                assert not meta["GT_future_in_condition"] and meta["camera_order"] == ["external","wrist"]
                target = teacher(current)
                losses = regions.losses(runtime.memories(features,current),target,regions.weights(cover[idx]))
                outcomes.append(dict(window=w,key=item["key"],spatial=[a.detach().cpu().tolist() for a in losses]))
                if (i+1) % 20 == 0:
                    print("ACTUAL_HELD_REGION_FORWARD",label,i+1,flush=True)
        assert fixed == fingerprint(runtime.model) and runtime.teacher is None
        results[label] = dict(fingerprint=fixed,rows=outcomes)
    write(directory/"completed.json",dict(utc=now(),plan=p["identity_sha256"],node=node["NodeList"],rows=results,
          new_optimizer_updates=0,new_rollouts=0,plus_inputs=0))


def audit(job):
    slurm_done(job)
    p,path = checked(),BASE/f"GPU_{job}/completed.json"
    actual = read(path)
    assert actual["plan"] == p["identity_sha256"]
    assert actual["new_optimizer_updates"] == actual["new_rollouts"] == actual["plus_inputs"] == 0
    global_rows = read(GLOBAL)["stages"]
    cols = (masks.TARGET,masks.CONTROL)
    comparisons = [
        [r["spatial"] for r in actual["rows"][arm]["rows"]]
        for arm in ARMS
    ]
    assert actual["rows"][ARMS[0]]["fingerprint"] != actual["rows"][ARMS[1]]["fingerprint"]
    for arm in ARMS:
        assert [r["window"] for r in actual["rows"][arm]["rows"]] == [x["window"] for x in p["held"]]
    for stage in masks.STAGES:
        rows = [global_rows[stage][r["index"]] for r in p["held"]]
        assert [r["window"] for r in rows] == [x["window"] for x in p["held"]]
        comparisons.append([[r["spatial"][c] for c in cols] for r in rows])
    w = np.stack(comparisons,axis=1)
    assert w.shape == (78,4,2,2) and np.isfinite(w).all()
    bucket = defaultdict(list)
    for entry,row in zip(p["held"],w,strict=True):
        bucket[entry["window"]["episode_index"]].append(row)
    group = np.stack([np.mean(v,axis=0) for v in bucket.values()])
    assert group.shape == (48,4,2,2)
    draws = np.random.default_rng(359).integers(len(group),size=(10000,len(group)))
    delta = group[:,0]-group[:,1]
    contrast = delta[:,0]-delta[:,1]
    result = dict(utc=now(),plan=p["identity_sha256"],source_sha256=sha(path),
                  held_episodes=48,held_windows=78,original_clean_only=True,policy_updated=False,
                  arm_order=[*ARMS,"common_10k","global_spatial_12500"],
                  region_order=list(ARMS),view_order=list(masks.VIEWS),regional_loss=group.mean(0).tolist(),
                  target_training_minus_displaced_training=delta.mean(0).tolist(),
                  delta_95_by_region_view=np.quantile(delta[draws].mean(1),[.025,.975],axis=0).tolist(),
                  target_region_minus_displaced_region_interaction=contrast.mean(0).tolist(),
                  interaction_95_by_view=np.quantile(contrast[draws].mean(1),[.025,.975],axis=0).T.tolist())
    dest = BASE/"verified.json"
    assert not dest.exists()
    write(dest,result)
    print(result,flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run","audit"))
    parser.add_argument("args",nargs="*")
    args = parser.parse_args()
    {"freeze":freeze,"run":run,"audit":audit}[args.stage](*args.args)
