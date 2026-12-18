"""Fix the clean wrist-height objective against the original native continuation."""

from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v227_clean_metric_geometry import depth
from v229_wrist_depth_policy import prepare as previous
from v230_gravity_height_readout import screen
from v231_gravity_height_alignment import qualify


BASE = Path(__file__).resolve().parent
OUT = BASE/"production"
PLAN = OUT/"plan.json"
ARM = "wrist_gravity_height"


def labels_for(split, archive, metric_depths, arrays, admitted, coef):
    from v204_local_foreground_alignment.data import DIM

    source = {}
    for r in archive["rows"][split]:
        w = r["window"]
        if "1" in r["pairs"]:
            source[w["episode_index"],w["frame"]] = w,r["pairs"]["1"]
    fitted, cursor = [],0
    for label in admitted:
        key = label["episode"],label["frame"]
        w,pairs = source[key]
        phase,task,z = metric_depths[(*key,"wrist_image")]
        assert task == label["task"] == w["task_index"] and phase == split == w["split"]
        positions = [[a,b] for a,b,_ in pairs if np.isfinite(z[[a,b]]).all()]
        assert len(positions)==label["pairs"]
        examples = []
        for pair in positions:
            assert arrays["episode"][cursor]==key[0]
            target = float(arrays["target"][cursor])
            strong = abs(target)>=screen.HEIGHT_DECISION
            if strong or split=="validation":
                examples.append(dict(pair=pair,target=target,sign_valid=bool(strong),
                    geometry=float(arrays["geometry"][cursor]@coef[:-DIM])))
            cursor += 1
        if examples:
            fitted.append(dict(window=w,pairs=examples))
    assert cursor==len(arrays["target"])
    return fitted


def checked():
    p = depth.read(PLAN)
    assert p["identity_sha256"]==digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert p["original_clean_only"] and all(sha(p)==h for p,h in p["source_sha256"].items())
    return p


def run():
    from v107_action_key_main.common import assert_training_allowed
    from v166_clean_object_motion_readout.probe import slurm_done
    from v204_local_foreground_alignment import data,fit
    from v227_clean_metric_geometry.recovery import depth_readout as reader

    assert_training_allowed()
    OUT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    matched = previous.checked()
    assert matched["checkpoint"]["step"]==10000 and matched["control"]["step"]==15000
    assert matched["shares_main_training_windows_and_seeds_with_native"] and len(matched["schedule"])==5000
    gradient_file = qualify.BASE/"verified_gradient.json"
    gradient = depth.read(gradient_file)
    slurm_done(gradient["job"])
    assert gradient["target_units"]=="metres" and gradient["original_clean_only"]
    assert gradient["verified_cases"]==gradient["nonzero_video_lora_gradients"]==10
    assert gradient["current_wrist_direct_only"] and gradient["policy_updates"]==gradient["scored_rollouts"]==0
    grad_source = qualify.BASE/f"GPU_{gradient['job']}"/"completed.json"
    assert sha(qualify.PLAN)==gradient["plan_sha256"] and sha(grad_source)==gradient["source_sha256"]
    qualification = depth.read(qualify.PLAN)
    measured_file = screen.BASE/"verified.json"
    physical = depth.read(measured_file)
    assert physical["original_clean_only"] and physical["comparison"]["mae"]["visual_gain"]["geometry"]["episode95"][0]>0
    calibration = depth.read(screen.CALIBRATION)["camera_calibration"]
    depth_contract, depth_plan = depth.read(reader.CONTRACT),depth.read(reader.PLAN)
    depth_labels = reader.verified_depth(depth_contract)
    archive, archive_proof = data.checked(),depth.read(reader.VISUAL_PROOF)
    tables = {depth.row_key(r):screen.wrist_indices(r["work_surface"])
              for rs in depth.read(screen.SURFACES)["eligible_masks"].values() for r in rs if r["view"]=="wrist_image"}
    episodes = {r["episode_index"]:r for r in depth.read(screen.DATASET)["episodes"]}
    records = {c["replay"]["episode"]:c["replay"] for shard in depth_plan["shards"]
               for task in shard for c in task["cases"]}
    partitions = [screen.fit_split(s,records,archive,archive_proof,depth_labels,tables,calibration,episodes)
                  for s in ("train","validation")]
    train,held = (r[0] for r in partitions)
    assert not set(train["episode"]) & set(held["episode"])
    weights = fit.weight_by_episode(train["episode"],np.ones(len(train["target"])))
    coef = reader.coefficient(reader.design(train,"visual"),train["target"],weights)
    np.testing.assert_allclose(coef[-data.DIM:],qualification["visual_weights"],rtol=0,atol=1e-10)
    score = reader.design(held,"visual")@coef
    error = abs(score-held["target"])
    holdout_mae = np.mean([error[held["episode"]==ep].mean() for ep in np.unique(held["episode"])])
    assert abs(holdout_mae-physical["comparison"]["mae"]["scores"]["visual"])<1e-10
    supervised,validation = (labels_for(s,archive,depth_labels,arrays,admitted,coef)
                             for s,(arrays,_,admitted) in zip(("train","validation"),partitions,strict=True))
    supervised = previous.label_order(supervised)
    assert sum(len(x["pairs"]) for x in validation)==1317
    assert all({r["window"]["task_index"] for r in rows}==set(range(10)) for rows in (supervised,validation))
    assert not {r["window"]["episode_index"] for r in supervised} & {r["window"]["episode_index"] for r in validation}
    schedule = [dict(r,wrist=(i//4)%len(supervised) if i%4==3 else None) for i,r in enumerate(matched["schedule"])]
    assert len(supervised)<=sum(r["wrist"] is not None for r in schedule)==1250
    lookup = {(r["window"]["episode_index"],r["window"]["frame"]):i for i,r in enumerate(supervised)}
    calibration_rows = [lookup[r["window"]["episode_index"],r["window"]["frame"]] for r in qualification["train_examples"]]
    assert len(calibration_rows)==10
    source = (Path(__file__),BASE/"train.py",BASE/"development.py",BASE/"ADMIT_CPU.sbatch",
              BASE/"TRAIN_GPU.sbatch",BASE/"DEVELOPMENT_CPU.sbatch",BASE/"DEVELOPMENT_GPU.sbatch",
              previous.PLAN,Path(previous.__file__),previous.BASE/"train.py",previous.BASE/"development.py",
              Path(screen.__file__),screen.BASE/"plan.json",measured_file,qualify.PLAN,Path(qualify.__file__),
              gradient_file,grad_source,reader.PLAN,reader.CONTRACT,reader.BASE/"verified.json",data.PLAN)
    p = {k:matched[k] for k in ("checkpoint","anchor_plan","control","validation_indices","cases","protocol")}
    p.update(utc=now(),original_clean_only=True,readout_parameters_frozen=True,original_action_protocol=True,
             shared_ordinary_training_from_v229=True,schedule=schedule,training_labels=supervised,held_labels=validation,
             calibration=calibration_rows,vision_weight=coef[-data.DIM:].tolist(),height_units="metres",
             huber_transition_metres=.02,coefficient_rule=matched["coefficient_rule"],source_sha256={str(p):sha(p) for p in source})
    p["identity_sha256"]=digest(p)
    write(PLAN,p)
    print("WRIST_HEIGHT_FIXED",len(supervised),len({r["window"]["episode_index"] for r in supervised}),
          len(validation),len({r["window"]["episode_index"] for r in validation}),p["identity_sha256"],flush=True)


if __name__ == "__main__":
    run()
