"""Prepare verified same-object 3D surface correspondences across clean cameras."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v201_clean_foreground_support import masks
from v227_clean_metric_geometry import depth
from v227_clean_metric_geometry.admitted import admitted_depth
from v230_gravity_height_readout import screen as camera
from v237_grip_relative_surface import prepare as surface
from v239_object_surface_correspondence.prepare import FOIL_DISTANCE, MAX_MATCH, project, read_states, self_test


BASE = Path(__file__).resolve().parent
SIM_TO_DATA = {"external": "image", "wrist": "wrist_image"}


def accepted_depth():
    source = admitted_depth.BASE/"verified.json"
    proof = depth.read(source)
    assert proof["only_original_clean"] and proof["policy_updates"] == proof["new_scored_rollouts"] == 0
    assert depth.read(admitted_depth.PLAN)["identity_sha256"] == proof["plan"]
    rows, sources = {}, {str(source):sha(source),str(admitted_depth.PLAN):sha(admitted_depth.PLAN)}
    for file, digest_value in proof["sources"].items():
        assert sha(file) == digest_value
        shard = depth.read(file)
        assert sha(shard["npz"]) == shard["sha256"]
        sources.update({file:digest_value, shard["npz"]:shard["sha256"]})
        with np.load(shard["npz"],allow_pickle=False) as pack:
            for row,z,quality in zip(shard["rows"],pack["depth_quantiles"],pack["valid_ray_fraction"],strict=True):
                assert row["static_world_geometry_check"]["p95_metres"] < .003
                key = depth.row_key(row)
                assert key not in rows
                rows[key]=(z,quality,row["split"],row["task"])
    return rows,sources


def object_pixels(depths,sources):
    verified = masks.BASE/"verified.json"
    proof = depth.read(verified)
    assert proof["original_clean_only"] and proof["policy_updates"]==proof["new_policy_rollouts"]==0
    rows = defaultdict(dict)
    sources[str(verified)] = sha(verified)
    for file, expected in proof["sources"].items():
        assert sha(file) == expected
        item = depth.read(file)
        assert item["plan"]==proof["plan"] and sha(item["coverage"])==item["coverage_sha256"]
        sources.update({file:expected,item["coverage"]:item["coverage_sha256"]})
        with np.load(item["coverage"],allow_pickle=False) as data:
            for row,fraction in zip(item["rows"],data["coverage"],strict=True):
                ep, frame, name, view = (row[k] for k in ("episode","frame","object","camera"))
                found = depths.get((ep,frame,view))
                if found is None:
                    continue
                z, hits, split, task = found
                assert split == row["split"] and task == item["task"]
                qualified = ((fraction.astype(float)/65535 >= surface.MIN_OBJECT) & (hits >= surface.MIN_OBJECT)
                             & np.isfinite(z).all(1) & (z[:,1]>=.07) &
                             (z[:,2]-z[:,0]<=surface.MAX_DEPTH_SPREAD_M))
                if qualified.any():
                    assert view not in rows[ep,frame,name]
                    rows[ep,frame,name][view]=(z[:,1],np.flatnonzero(qualified))
    return rows


def match(cameras, geometry, state, counts):
    world, cells, poses = {}, {}, {}
    for sim,data in SIM_TO_DATA.items():
        g=geometry[sim]
        origin, rotation = (np.asarray(g["world_xyz"]),np.asarray(g["world_rotation"])) if sim=="external" else camera.camera(state,g)
        z,cells[sim] = cameras[data]
        world[sim] = origin+(camera.rays(g["fovy"])@rotation.T)*z[:,None]
        poses[sim]=(origin,rotation,g["fovy"])
    wrist = cells["wrist"]
    wrists = world["wrist"][wrist]
    wrist = wrist[np.linalg.norm(wrists-state[:3],axis=1)<=surface.MAX_TOOL_DISTANCE_M]
    if not len(wrist):
        return []
    counts["near_wrist_cells"]+=len(wrist)
    old, visible = project(world["wrist"][wrist],*poses["external"])
    legal = visible & np.isin(old,cells["external"])
    counts["projected_same_object_cells"]+=int(legal.sum())
    pairs=[]
    for q,p in zip(wrist[legal],old[legal],strict=True):
        distances=np.linalg.norm(world["external"][cells["external"]]-world["wrist"][q],axis=1)
        local=float(np.linalg.norm(world["external"][p]-world["wrist"][q]))
        back, ok=project(world["external"][[p]],*poses["wrist"])
        if local>MAX_MATCH or not ok[0] or back[0]!=q:
            continue
        counts["bidirectional_metric_matches"]+=1
        other = np.flatnonzero((distances>=FOIL_DISTANCE[0]) & (distances<=FOIL_DISTANCE[1]))
        if len(other):
            best = other[np.argmin(distances[other])]
            pairs.append(dict(wrist=int(q),external=int(p),external_same_object_foil=int(cells["external"][best]),
                              positive_metres=local,negative_metres=float(distances[best])))
    return pairs


def test_stereo():
    self_test()
    ray = camera.rays(75.)
    state = np.r_[.2*(ray[51]-ray[50]),0.,0.,0.]
    geometry = dict(external=dict(world_xyz=np.zeros(3),world_rotation=np.eye(3),fovy=75.),
                    wrist=dict(grip_to_camera_in_hand=np.zeros(3),hand_to_camera_rotation=np.eye(3),fovy=75.))
    z=np.full(196,.2)
    data=dict(image=(z,np.arange(196)),wrist_image=(z,np.array([50])))
    pairs=match(data,geometry,state,Counter())
    assert len(pairs)==1 and pairs[0]["external"]==51 and pairs[0]["wrist"]==50
    assert pairs[0]["positive_metres"]<1e-10 and pairs[0]["negative_metres"]>=FOIL_DISTANCE[0]


def run():
    test_stereo()
    original=masks.checked()
    states, by_episode, counts = {}, defaultdict(list), defaultdict(Counter)
    cases={x["replay"]["episode"]:x for task in original["tasks"] for x in task["cases"]}
    episodes={e["episode_index"]:e for e in depth.read(camera.DATASET)["episodes"]}
    calibration=depth.read(camera.CALIBRATION)
    assert not calibration["used_Plus"] and depth.read(camera.AXES)["signs"]==[-1,-1]
    depths,sources=accepted_depth()
    pixels=object_pixels(depths,sources)
    for (ep,frame,obj),views in sorted(pixels.items()):
        row=episodes[ep]
        split=row["split"]
        if set(views)!=set(SIM_TO_DATA.values()):
            continue
        counts[split]["same_object_in_two_verified_views"]+=1
        if ep not in states:
            states[ep],_=read_states(ep,cases,episodes,sources)
        geom=calibration["camera_calibration"][row["instruction"]]["geometry"]
        pairs=match(views,geom,states[ep][frame],counts[split])
        if pairs:
            chosen=sorted(pairs,key=lambda r:digest([240,ep,frame,r["wrist"]]))[:4]
            by_episode[ep].append(dict(episode=ep,frame=frame,object=obj,split=split,task=row["task_index"],pairs=chosen))
    rows={key:[] for key in ("train","validation")}
    for ep,group in sorted(by_episode.items()):
        rows[episodes[ep]["split"]].extend(sorted(group,key=lambda r:digest([240,ep,r["frame"],r["object"]]))[:8])
    output=BASE/"plan.json"
    assert not output.exists()
    inputs=(Path(__file__),BASE/"PREPARE_CPU.sbatch",masks.PLAN,camera.DATASET,camera.CALIBRATION,camera.AXES)
    sources.update({str(f):sha(f) for f in inputs})
    coverage={k:dict(windows=len(v),episodes=len({r["episode"] for r in v}),tasks=sorted({r["task"] for r in v}),
                     tiles=sum(len(r["pairs"]) for r in v),stages=counts[k]) for k,v in rows.items()}
    record=dict(utc=now(),original_clean_only=True,no_physical_augmentation=True,new_policy_updates=0,new_rollouts=0,
                maximum_distance_m=MAX_MATCH,foil_distance_m=list(FOIL_DISTANCE),coverage=coverage,rows=rows,source_sha256=sources)
    record["identity_sha256"]=digest(record)
    write(output,record)
    print("SAME_FRAME_STEREO_SURFACE_COVERAGE",coverage,flush=True)


if __name__=="__main__":
    run()
