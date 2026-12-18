"""Freeze clean-only wrist depth supervision against the existing native continuation."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v216_contact_direct import production as control
from v216_contact_direct.live_readback import json_lines
from v217_visual_proprio_reliability import probe as anchor
from v227_clean_metric_geometry import depth
from v228_action_metric_depth import qualify


BASE = Path(__file__).resolve().parent
OUT = BASE / "production"
PLAN = OUT / "plan.json"
START, END = 10000, 15000
ARM = "wrist_metric_depth"
NATIVE = control.OUT / "GPU_7214347_matched_native"


def grouped_wrist(split, archive, label_map, selected, weights):
    from v227_clean_metric_geometry.recovery import depth_readout as reader
    from v204_local_foreground_alignment.data import DIM

    groups = []
    cursor = 0
    for source in archive["rows"][split]:
        w = source["window"]
        for view, pairs in source["pairs"].items():
            camera = int(view)
            key = reader.frame_key(w, camera)
            record = label_map.get(key)
            if record is None:
                continue
            partition, task, tiles = record
            assert partition == w["split"] == split and task == w["task_index"]
            rows = []
            for first, second, _ in pairs:
                z = tiles[[first,second]].astype(np.float64)
                if not np.isfinite(z).all():
                    continue
                assert selected["episode"][cursor] == w["episode_index"] and selected["camera"][cursor] == camera
                target = float(np.log(z[0])-np.log(z[1]))
                assert abs(target-selected["target"][cursor]) < 1e-12
                strong = bool(abs(z[0]-z[1]) >= reader.MIN_DEPTH_DIFFERENCE)
                if camera == 1 and (split == "validation" or strong):
                    rows.append(dict(pair=[first,second], target=target, sign_valid=strong,
                                     geometry=float(selected["geometry"][cursor]@weights[:-DIM])))
                cursor += 1
            if rows:
                groups.append(dict(window=w, pairs=rows))
    assert cursor == len(selected["target"])
    return groups


def label_order(groups):
    ordered = sorted(groups, key=lambda row:digest([229,row["window"]]))
    episodes = defaultdict(list)
    for row in ordered:
        episodes[row["window"]["episode_index"]].append(row)
    return [row for j in range(max(map(len,episodes.values()))) for group in episodes.values() for row in group[j:j+1]]


def checked():
    p = depth.read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert p["original_clean_only"] and all(sha(p)==h for p,h in p["source_sha256"].items())
    return p


def run():
    from v107_action_key_main.common import assert_training_allowed
    from v166_clean_object_motion_readout.probe import slurm_done
    from v204_local_foreground_alignment import data, fit
    from v227_clean_metric_geometry.recovery import depth_readout as reader

    assert_training_allowed()
    assert not PLAN.exists()
    OUT.mkdir(exist_ok=True)
    gradient = qualify.BASE/"verified_gradient_7217995.json"
    diagnostic = qualify.BASE/"GPU_7217995"/"completed.json"
    evidence = depth.read(gradient)
    slurm_done("7217995")
    assert evidence["plan_sha256"] == sha(qualify.PLAN) and evidence["source_sha256"] == sha(diagnostic)
    assert evidence["stats"]["wrist"]["all_nonzero_video_lora_gradient"]
    assert evidence["policy_updates"] == evidence["new_rollouts"] == 0
    isolation = qualify.BASE/"verified_view_isolation.json"
    depth_readout = reader.BASE/"depth_readout_verified.json"
    view = depth.read(isolation)
    assert view["original_clean_only"] and view["original_readout_sha256"] == sha(depth_readout)
    assert view["result"]["wrist"]["single_view_mae"]["visual_gain"]["geometry"]["episode95"][0] > 0
    contract = depth.read(reader.CONTRACT)
    assert all(sha(p)==h for p,h in contract["source_sha256"].items())
    labels = reader.verified_depth(contract)
    archive, archive_proof = data.checked(), depth.read(reader.VISUAL_PROOF)
    assert archive["checkpoint_sha256"] == evidence["checkpoint_sha256"]
    train, held = (reader.partition(archive,archive_proof,labels,s,i)
                   for i,s in enumerate(reader.PARTITIONS))
    wt = fit.weight_by_episode(train["episode"], np.ones(len(train["target"])))
    coef = reader.coefficient(reader.design(train,"visual"),train["target"],wt)
    qualification = depth.read(qualify.PLAN)
    np.testing.assert_allclose(coef[-data.DIM:],qualification["visual_weights"],rtol=0,atol=1e-10)
    training = label_order(grouped_wrist("train",archive,labels,train,coef))
    validation = grouped_wrist("validation",archive,labels,held,coef)
    train_episodes = {r["window"]["episode_index"] for r in training}
    held_episodes = {r["window"]["episode_index"] for r in validation}
    assert not train_episodes & held_episodes
    assert all({r["window"]["task_index"] for r in rows}==set(range(10)) for rows in (training,validation))
    assert sum(len(r["pairs"]) for r in validation)==1371
    datasets = ROOT/"dataset_split_v3.json"
    episode = {r["episode_index"]:r for r in depth.read(datasets)["episodes"]}
    for s,rows in (("train",training),("validation",validation)):
        for r in rows:
            w = r["window"]
            ep = episode[w["episode_index"]]
            assert w["split"]==s==ep["split"] and w["task_index"]==ep["task_index"]
            assert 0<=w["frame"]<ep["length"]
    match = control.checked()
    parent = anchor.checked()
    assert parent["checkpoint"]["receipt"]["sha256"]==match["parent_10k"] and parent["checkpoint"]["step"]==START
    native_receipt = depth.read(NATIVE/"completed.json")
    slurm_done("7213078_0")
    assert native_receipt["plan"]==match["identity_sha256"] and native_receipt["point"]["step"]==END
    assert native_receipt["point"]["full_restore_exact"]
    assert sha(NATIVE/"updates.jsonl")==native_receipt["updates_sha256"]
    reference = json_lines(NATIVE/"updates.jsonl")
    schedule = []
    for i,(row,prior) in enumerate(zip(match["schedule"],reference,strict=True)):
        assert (row["index"]+1,row["reference"]["key"])==(prior["step"],prior["key"])
        assert row["index"]==START+i and row["window"]["split"]=="train"
        assert row["window"]["episode_index"] not in held_episodes
        index = (i//4)%len(training) if i%4==3 else None
        schedule.append(dict(index=row["index"],window=row["window"],key=row["reference"]["key"],wrist=index))
    assert len(schedule)==END-START and len({r["window"]["episode_index"] for r in schedule})==308
    sampled = {training[r["wrist"]]["window"]["episode_index"] for r in schedule if r["wrist"] is not None}
    assert sampled==train_episodes
    lookup = {(r["window"]["episode_index"],r["window"]["frame"]):i for i,r in enumerate(training)}
    calibration = [lookup[r["window"]["episode_index"],r["window"]["frame"]]
                   for r in qualification["train_examples"] if r["view"]==1]
    assert len(calibration)==10
    sources = (Path(__file__),BASE/"train.py",BASE/"development.py",BASE/"TRAIN_GPU.sbatch",
               BASE/"DEVELOPMENT_GPU.sbatch",BASE/"DEVELOPMENT_CPU.sbatch",gradient,diagnostic,isolation,depth_readout,
               qualify.PLAN,Path(qualify.__file__),reader.CONTRACT,reader.BASE/"verified.json",datasets,control.PLAN,anchor.PLAN,
               NATIVE/"completed.json",NATIVE/"updates.jsonl",NATIVE/"initial.json",NATIVE/"validation_15000.json")
    p = dict(utc=now(),original_clean_only=True,readout_parameters_frozen=True,original_action_protocol=True,
             shares_main_training_windows_and_seeds_with_native=True,checkpoint=parent["checkpoint"],
             anchor_plan=parent["anchor_plan"],control=native_receipt["point"],validation_indices=match["validation_indices"],
             schedule=schedule,training_labels=training,held_labels=validation,calibration=calibration,
             vision_weight=coef[-data.DIM:].tolist(),coefficient_rule="min(0.10/median,0.30/p95) from wrist auxiliary/action LoRA norms",
             cases=match["cases"],protocol=match["protocol"],source_sha256={str(p):sha(p) for p in sources})
    p["identity_sha256"] = digest(p)
    write(PLAN,p)
    print("WRIST_DEPTH_FIXED",len(training),len(train_episodes),len(validation),len(held_episodes),p["identity_sha256"],flush=True)


if __name__ == "__main__":
    run()
