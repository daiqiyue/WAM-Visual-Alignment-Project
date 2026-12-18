"""Test gravity-aligned workspace height using original clean camera and depth records."""

from collections import Counter
from pathlib import Path
import os

import numpy as np
from scipy.spatial.transform import Rotation

from v33.common import ROOT, digest, now, sha, write
from v227_clean_metric_geometry import depth


BASE = Path(__file__).resolve().parent
CALIBRATION = ROOT/"alignment/v142_projected_grasp/completed.json"
AXES = CALIBRATION.with_name("dataset_pixel_axes.json")
SURFACES = ROOT/"alignment/v222_clean_surface_coverage/verified.json"
DATASET = ROOT/"dataset_split_v3.json"
WIDTH, GRID = 256, 14
MAX_TABLE_RESIDUAL = .006
MIN_TABLE_POINTS = 6
HEIGHT_DECISION = .01


def rays(fovy):
    bounds = (np.arange(GRID+1)*WIDTH)//GRID
    centres = (bounds[1:]+bounds[:-1])/2-.5
    y,x = np.meshgrid(centres,centres,indexing="ij")
    focal = WIDTH*.5/np.tan(np.deg2rad(.5*fovy))
    return np.stack(((127.5-x)/focal,(127.5-y)/focal,-np.ones_like(x)),axis=-1).reshape(-1,3)


def camera(state, rig):
    hand = Rotation.from_rotvec(state[3:6]).as_matrix()
    rotation = hand@np.asarray(rig["hand_to_camera_rotation"])
    origin = state[:3]+hand@np.asarray(rig["grip_to_camera_in_hand"])
    return origin,rotation


def height(z, origin, rotation, pixel_rays):
    vertical = pixel_rays@rotation[2]
    return origin[2]+vertical*z,vertical


def table_check(world_height, indices):
    z = world_height[indices]
    z = z[np.isfinite(z)]
    if len(z)<MIN_TABLE_POINTS:
        return None
    delta = abs(z-z[:,None])
    row = np.argmax((delta<=MAX_TABLE_RESIDUAL).sum(1))
    inlier = z[delta[row]<=MAX_TABLE_RESIDUAL]
    if len(inlier)<max(MIN_TABLE_POINTS,.8*len(z)):
        return None
    centre = float(np.median(inlier))
    error = float(np.quantile(abs(inlier-centre),.95))
    if error>MAX_TABLE_RESIDUAL:
        return None
    return dict(near_horizontal_table_tiles=len(inlier),available_table_tiles=len(z),
                inferred_table_z_metres=centre,observed_p95_metres=error)


def wrist_indices(full):
    v = np.asarray(full,dtype=np.int64)
    y,x = np.divmod(v,28)
    assert np.all(y<14) and np.all((x>=14)&(x<28))
    return 14*y+x-14


def preflight():
    pix = rays(75)
    targets = np.zeros(196)
    for rotation in (Rotation.from_euler("x",20,degrees=True).as_matrix(),
                     Rotation.from_euler("yz",[20,40],degrees=True).as_matrix()):
        origin = np.array([0.,0.,1.])
        vertical = pix@rotation[2]
        targets[0],targets[19] = .07,-.02
        expected = .8+targets
        z = (expected-origin[2])/vertical
        recovered,_ = height(z,origin,rotation,pix)
        np.testing.assert_allclose(recovered,expected,atol=1e-10,rtol=0)
        assert abs(recovered[0]-recovered[19]-.09)<1e-10
        assert table_check(recovered,np.arange(32))["near_horizontal_table_tiles"]==30
    assert table_check(np.arange(196)*.01,np.arange(12)) is None
    assert wrist_indices([14,27,42,391]).tolist()==[0,13,14,195]


def fit_split(split, records, archive, visual_proof, labels, tables, rigs, episodes):
    import pyarrow.parquet as pq
    from v204_local_foreground_alignment import fit
    from v227_clean_metric_geometry.recovery import depth_readout as readout

    i = ("train","validation").index(split)
    job,node = visual_proof["jobs"][str(i)]
    data = fit.read_pairs(archive,split,job,node)
    tally, selected, targets, pose, group, accepted = Counter(),[],[],[],[],[]
    states = {}
    index = 0
    for row in archive["rows"][split]:
        w = row["window"]
        for view, pairs in row["pairs"].items():
            start = index
            index += len(pairs)
            if int(view)!=1:
                continue
            key = readout.frame_key(w,1)
            if key not in labels:
                tally["no_verified_depth"] += 1
                continue
            episode,frame,_ = key
            phase, task, distance = labels[key]
            assert phase==w["split"]==split and task==w["task_index"]
            ep = episodes[episode]
            assert ep["split"]==split and ep["task_index"]==task
            rig = rigs[ep["instruction"]]["geometry"]["wrist"]
            if episode not in states:
                trace = records[episode]
                assert trace["split"]==split
                path = ROOT/trace["original_parquet"]
                assert sha(path)==trace["parquet_sha256"]
                column = pq.read_table(path,columns=["observation.state"]).column("observation.state")
                states[episode] = np.stack(column.to_pylist())
                assert len(states[episode])==ep["length"]
            observed = states[episode][frame]
            centre,rotation = camera(observed,rig)
            field,vertical = height(distance,centre,rotation,rays(rig["fovy"]))
            evidence = table_check(field,tables[key])
            if evidence is None:
                tally["no_stable_table_support"] += 1
                continue
            used = 0
            for j,(a,b,_) in enumerate(pairs):
                if not np.isfinite(field[[a,b]]).all():
                    continue
                k = start+j
                assert data["camera"][k]==1 and data["episode"][k]==episode
                selected.append(k)
                group.append(episode)
                targets.append(field[a]-field[b])
                u,v = vertical[[a,b]]
                # Pose-only control uses calibrated ray angles and the observed wrist pose.
                pose.append([u,v,u-v,u*u-v*v,(u-v)*centre[2],*centre, *rotation[2], *observed[6:8]])
                used += 1
            if used:
                accepted.append(dict(episode=episode,frame=frame,task=task,pairs=used,**evidence))
            else:
                tally["no_two_finite_tile_depths"] += 1
    assert index==len(data["episode"])
    target = np.asarray(targets,dtype=np.float64)
    part = dict(episode=np.asarray(group),target=target,visual=data["visual"][selected],shifted=data["shifted"][selected],
                geometry=np.c_[np.eye(10)[data["task"][selected]],data["geometry"][selected],np.asarray(pose).reshape(-1,13)],
                valid_sign=abs(target)>=HEIGHT_DECISION)
    return part,dict(views=len(accepted),episodes=len(set(group)),pairs=len(targets),
                     tasks=sorted({r["task"] for r in accepted}),omissions=dict(tally)),accepted


def run():
    from v204_local_foreground_alignment import data, fit
    from v227_clean_metric_geometry.recovery import depth_readout as reader

    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    preflight()
    result = BASE/"verified.json"
    planned = BASE/"plan.json"
    assert not result.exists() and not planned.exists()
    signed = depth.read(reader.PLAN)
    readout = depth.read(reader.CONTRACT)
    calibration, axes, surfaces, dataset = (depth.read(p) for p in (CALIBRATION,AXES,SURFACES,DATASET))
    assert not calibration["used_Plus"] and calibration["used_original_clean_proprio_only"]
    assert axes["only_original_clean_images"] and axes["signs"]==[-1,-1]
    assert surfaces["original_clean_only"] and surfaces["identity_sha256"]==signed["source_labels"]
    archive, visual_proof = data.checked(),depth.read(reader.VISUAL_PROOF)
    assert all(sha(p)==h for p,h in readout["source_sha256"].items())
    paths = (Path(__file__),BASE/"PROBE_CPU.sbatch",CALIBRATION,AXES,SURFACES,DATASET,
             reader.PLAN, reader.CONTRACT,reader.BASE/"verified.json",data.PLAN,reader.VISUAL_PROOF)
    plan = dict(utc=now(),original_clean_only=True,wrist_only=True,native_first_reader=True,
                maximum_table_inlier_residual_metres=MAX_TABLE_RESIDUAL,minimum_table_inliers=MIN_TABLE_POINTS,
                minimum_table_fraction=.8,heldout_sign_threshold_metres=HEIGHT_DECISION,
                comparisons=["pose_and_tile_coordinates","pose_and_real_vision","pose_and_shifted_vision"],
                source_sha256={str(p):sha(p) for p in paths},new_scored_rollouts=0,shared_writes=0,policy_updates=0)
    plan["identity_sha256"]=digest(plan)
    write(planned,plan)
    table = {depth.row_key(r):wrist_indices(r["work_surface"]) for rows in surfaces["eligible_masks"].values()
             for r in rows if r["view"]=="wrist_image"}
    records = {c["replay"]["episode"]:c["replay"] for shard in signed["shards"] for task in shard for c in task["cases"]}
    labels = reader.verified_depth(readout)
    episodes = {r["episode_index"]:r for r in dataset["episodes"]}
    train, held = [fit_split(s,records,archive,visual_proof,labels,table,calibration["camera_calibration"],episodes)
                   for s in ("train","validation")]
    x, y = train[0], held[0]
    assert not set(x["episode"]) & set(y["episode"])
    values = None
    if len(x["target"]) and len(y["target"]):
        weight = fit.weight_by_episode(x["episode"],np.ones(len(x["target"])))
        pred = {name:reader.design(y,name)@reader.coefficient(reader.design(x,name),x["target"],weight)
                for name in ("geometry","visual","shifted")}
        pred["zero_height_change"] = np.zeros_like(y["target"])
        values = {k:reader.scores(y,pred,mask,k) for k,mask in
                  (("mae",np.ones_like(y["target"],dtype=bool)),("sign",y["valid_sign"]))}
    write(result,dict(utc=now(),plan=plan["identity_sha256"],comparison=values,
                      coverage=dict(train=train[1],validation=held[1]),heldout_table_checks=held[2],
                      original_clean_only=True,shared_writes=0,policy_updates=0,new_scored_rollouts=0))
    print("GRAVITY_HEIGHT_READOUT",train[1],held[1],values,flush=True)


if __name__ == "__main__":
    run()
