"""Compare transport on the original clean wrist grid with same-index history."""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import os

import numpy as np

from v33.common import digest, now, sha, write
from v227_clean_metric_geometry import depth
from v230_gravity_height_readout import screen as geometry


BASE = Path(__file__).resolve().parent
AGES = (8,16,24)
GRID = 14


def pixels():
    edges = (np.arange(GRID+1)*256)//GRID
    centres = (edges[:-1]+edges[1:])/2-.5
    y,x = np.meshgrid(centres,centres,indexing="ij")
    return centres,np.stack((x,y),axis=-1).reshape(-1,2)


def lift(frame, indices):
    return frame["origin"] + frame["depth"][indices,None]*frame["world_rays"][indices]


def previous_tiles(current, old, indices, plane):
    rays = current["world_rays"][indices]
    z = np.divide(plane-current["origin"][2],rays[:,2],out=np.full(len(indices),np.nan),
                  where=abs(rays[:,2])>1e-8)
    points = current["origin"] + rays*z[:,None]
    camera = (points-old["origin"])@old["rotation"]
    d = -camera[:,2]
    focal = 128/np.tan(np.deg2rad(old["fovy"]*.5))
    p = 127.5-np.divide(focal*camera[:,:2],d[:,None],out=np.full((len(d),2),np.nan),where=d[:,None]>1e-8)
    visible = (z>0)&(z<=1.5)&(d>0)&(d<=1.5)&np.isfinite(p).all(1)&((p>=-.5)&(p<255.5)).all(1)
    centres,grid = pixels()
    x = np.argmin(abs(p[:,0,None]-centres),axis=1)
    y = np.argmin(abs(p[:,1,None]-centres),axis=1)
    return 14*y+x,visible,np.linalg.norm(p-grid[indices],axis=1)


def preflight():
    fovy = 75.
    world_rays = geometry.rays(fovy)
    rotation = np.eye(3)
    frame = dict(world_rays=world_rays,depth=np.full(196,.5),rotation=rotation,origin=np.array([0.,0.,1.]),fovy=fovy)
    chosen = np.array([6*14+4,5*14+8,2*14+11])
    found, flags, moved = previous_tiles(frame,frame,chosen,.5)
    assert np.array_equal(found,chosen) and flags.all()
    np.testing.assert_allclose(moved,0,atol=1e-10,rtol=0)
    step = (pixels()[0][5]-pixels()[0][4])*.5/(128/np.tan(np.deg2rad(fovy/2)))
    family = dict(frame,origin=frame["origin"]+np.array([step,0.,0.]))
    found, flags, _ = previous_tiles(frame,family,chosen,.5)
    assert flags[0] and found[0]==chosen[0]+1
    assert np.linalg.norm(lift(frame,chosen[:1])-lift(family,found[:1]))<1e-10


def observations(records,tables,labels,calibration,episodes):
    import pyarrow.parquet as pq
    from v33.common import ROOT

    by_episode,tally,states = defaultdict(dict),Counter(),{}
    for (ep,t,view),(split,task,z) in labels.items():
        if view!="wrist_image":
            continue
        metadata = episodes[ep]
        assert metadata["split"]==split and metadata["task_index"]==task
        record = records[ep]
        if ep not in states:
            path = ROOT/record["original_parquet"]
            assert sha(path)==record["parquet_sha256"]
            states[ep] = np.stack(pq.read_table(path,columns=["observation.state"]).column(0).to_pylist())
            assert len(states[ep])==metadata["length"]
        rig = calibration[metadata["instruction"]]["geometry"]["wrist"]
        origin,rotation = geometry.camera(states[ep][t],rig)
        camera_rays = geometry.rays(rig["fovy"])
        true, _ = geometry.height(z,origin,rotation,camera_rays)
        idx = tables[ep,t,view]
        table = geometry.table_check(true,idx)
        if table is None:
            tally[f"{split}_rejected_plane"]+=1
            continue
        idx = idx[np.isfinite(true[idx])&(abs(true[idx]-table["inferred_table_z_metres"])<=geometry.MAX_TABLE_RESIDUAL)]
        assert len(idx)>=geometry.MIN_TABLE_POINTS
        by_episode[split,ep,task][t] = dict(fovy=rig["fovy"],origin=origin,rotation=rotation,
                   world_rays=camera_rays@rotation.T,depth=z,table_tiles=idx,table_height=table["inferred_table_z_metres"])
        tally[f"{split}_accepted_plane"]+=1
    return by_episode,dict(tally)


def fit_planes(data):
    levels=defaultdict(list)
    for (split,_,task),frames in data.items():
        if split=="train":
            levels[task].append(np.median([r["table_height"] for r in frames.values()]))
    assert sorted(levels)==list(range(10))
    return {k:dict(world_z=float(np.median(z)),training_episodes=len(z),iqr=np.quantile(z,[.25,.75]).tolist())
            for k,z in levels.items()}


def held_pairs(data,planes):
    rows=[]
    for (split,ep,task),frames in sorted(data.items()):
        if split!="validation":
            continue
        for p,c in combinations(sorted(frames),2):
            age=c-p
            if age not in AGES:
                continue
            current,old=frames[c],frames[p]
            inds=current["table_tiles"]
            targets,visible,displacement=previous_tiles(current,old,inds,planes[task]["world_z"])
            oracle=np.isin(targets,old["table_tiles"])&visible
            same=np.isin(inds,old["table_tiles"])
            both=oracle&same
            true=lift(current,inds[both])
            warped=np.linalg.norm(true-lift(old,targets[both]),axis=1)
            unwarped=np.linalg.norm(true-lift(old,inds[both]),axis=1)
            rows.append(dict(age=age,episode=ep,task=task,previous=p,current=c,
                targets=len(inds),visible=int(visible.sum()),warped_support=int(oracle.sum()),same_support=int(same.sum()),
                jointly_supported=int(both.sum()),warp_distance_metres=warped.tolist(),
                same_distance_metres=unwarped.tolist(),median_transport_pixels=float(np.median(displacement[visible])) if visible.any() else None))
    return rows


def summarize(rows):
    by_window=defaultdict(lambda:[[],[]])
    for r in rows:
        by_window[r["episode"]][0].extend(r["same_distance_metres"])
        by_window[r["episode"]][1].extend(r["warp_distance_metres"])
    paired=np.asarray([(np.mean(a),np.mean(b)) for a,b in by_window.values() if a],dtype=float)
    result=dict(eligible_frames=len(rows),episodes=len(by_window),
                tasks=sorted({r["task"] for r in rows}),
                tile_counts={k:sum(r[k] for r in rows) for k in
                    ("targets","visible","warped_support","same_support","jointly_supported")})
    if len(paired):
        a,b=paired.mean(0)
        delta=paired[:,0]-paired[:,1]
        ix=np.random.default_rng(233).integers(0,len(delta),size=(10000,len(delta)))
        result.update(paired_episodes=len(paired),same_error_metres=float(a),transport_error_metres=float(b),
                      paired_improvement_95_m=np.quantile(delta[ix].mean(1),[.025,.975]).tolist())
    return result


def run():
    from v227_clean_metric_geometry.recovery import depth_readout as reader

    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    preflight()
    planned=BASE/"plan.json"
    assert not planned.exists()
    signed,contract=depth.read(reader.PLAN),depth.read(reader.CONTRACT)
    assert all(sha(p)==h for p,h in contract["source_sha256"].items())
    calib=depth.read(geometry.CALIBRATION)
    axes=depth.read(geometry.AXES)
    assert not calib["used_Plus"] and axes["signs"]==[-1,-1] and axes["only_original_clean_images"]
    masks=depth.read(geometry.SURFACES)
    assert masks["identity_sha256"]==signed["source_labels"] and masks["original_clean_only"]
    inputs=(Path(__file__),BASE/"CHECK_CPU.sbatch",geometry.CALIBRATION,geometry.AXES,geometry.SURFACES,
            geometry.DATASET,Path(geometry.__file__),reader.PLAN,reader.CONTRACT,reader.BASE/"verified.json")
    body=dict(utc=now(),original_clean_only=True,ages=list(AGES),calibration="train-only median of original episode medians",
              heldout_scope="same original demonstration, previous and current validated wrist views",
              measures=["native same-index prior cell","calibrated static-plane transport"],
              source_sha256={str(p):sha(p) for p in inputs},policy_updates=0,scored_rollouts=0,shared_writes=0)
    body["identity_sha256"]=digest(body)
    write(planned,body)
    tables={depth.row_key(r):geometry.wrist_indices(r["work_surface"]) for group in masks["eligible_masks"].values()
            for r in group if r["view"]=="wrist_image"}
    records={c["replay"]["episode"]:c["replay"] for shard in signed["shards"] for task in shard for c in task["cases"]}
    labels=reader.verified_depth(contract)
    episodes={r["episode_index"]:r for r in depth.read(geometry.DATASET)["episodes"]}
    data,coverage=observations(records,tables,labels,calib["camera_calibration"],episodes)
    planes=fit_planes(data)
    scored=held_pairs(data,planes)
    stats={"all":summarize(scored),**{str(age):summarize([r for r in scored if r["age"]==age]) for age in AGES}}
    write(BASE/"verified.json",dict(utc=now(),plan=body["identity_sha256"],original_clean_only=True,
        training_plane_medians=planes,camera_plane_coverage=coverage,heldout_stats=stats,pairs=scored,
        policy_executed=False,policy_updates=0,new_rollouts=0,shared_writes=0))
    print("WRIST_PLANE_TRANSPORT",stats,flush=True)


if __name__ == "__main__":
    run()
