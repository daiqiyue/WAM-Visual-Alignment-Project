"""Estimate clean workspace interiors from camera, instruction and current end-effector pose."""

from collections import defaultdict
from pathlib import Path
import os

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from v33.common import ROOT, digest, now, sha, write
from v222_clean_surface_coverage.coverage import BASE as SOURCE, field_rows, read


BASE = Path(__file__).resolve().parent
SPLIT = ROOT / "dataset_split_v3.json"
FIELDS = ["episode_index", "frame_index", "observation.state"]
NEIGHBORS = 12
POSITION_SCALE = .10
ROTATION_SCALE = .35
VIEWS = ("image", "wrist_image")


def original_metadata():
    mask_path = SOURCE / "verified.json"
    labels = read(mask_path)
    assert labels["identity_sha256"] == digest({key:value for key,value in labels.items() if key!="identity_sha256"})
    assert labels["original_clean_only"] and labels["new_rollouts"] == labels["shared_writes"] == 0
    assert all(sha(path) == h for path,h in labels["source_sha256"].items())
    legacy = read(Path(read(SOURCE/"plan.json")["parent_support"]))
    tasks = set(range(10))
    legacy_paths = [path for path in legacy["source_sha256"] if Path(path).name=="completed.json"]
    new_paths = [path for path in labels["source_sha256"] if Path(path).name=="completed.json" and Path(path).parent.parent==SOURCE]
    assert len(legacy_paths) == len(new_paths) == 2
    old = field_rows(legacy_paths,legacy["plan"],tasks)
    new = field_rows(new_paths,labels["plan"],tasks)
    old.update(new)
    return labels, old


def load_rows():
    split = read(SPLIT)
    episodes = {r["episode_index"]:r for r in split["episodes"]}
    original = ROOT/"phase1/assets"/split["repo_id"]/"data/chunk-000"
    labels, all_fields = original_metadata()
    data, sources = {}, {}
    for group in ("train","validation"):
        records = labels["eligible_masks"][group]
        tables = {}
        cells, poses = [], []
        for row in records:
            e,t,v = (row[k] for k in ("episode","frame","view"))
            assert row["split"] == episodes[e]["split"] == group and episodes[e]["task_index"] == row["task"]
            if e not in tables:
                f=original/f"episode_{e:06d}.parquet"
                table=pq.read_table(f,columns=FIELDS)
                assert len(table)==episodes[e]["length"]
                assert table["episode_index"].to_pylist()==[e]*len(table)
                assert table["frame_index"].to_pylist()==list(range(len(table)))
                tables[e]=np.asarray(table["observation.state"].to_pylist(),dtype=np.float32)
                assert tables[e].shape==(len(table),8) and np.isfinite(tables[e]).all()
                sources[str(f)]=sha(f)
            archived, field=all_fields[e,t,v]
            assert all(archived[k]==row[k] for k in ("episode","frame","view","split","task"))
            cells.append(field[1]>=.98*65535)
            poses.append(tables[e][t,:6])
        data[group]=dict(records=records,cells=np.stack(cells),poses=np.stack(poses))
    assert not {r["episode"] for r in data["train"]["records"]}&{r["episode"] for r in data["validation"]["records"]}
    return data,sources,labels["identity_sha256"]


def features(poses):
    return poses[:,:3].astype(np.float64),Rotation.from_rotvec(poses[:,3:6]).as_quat()


def neighbors(query, bank, episode, excluded=None):
    xyz,quat=query
    bx,bq=bank
    separation=np.linalg.norm(bx-xyz,axis=-1)
    rotation=2*np.arccos(np.clip(np.abs(bq@quat),0,1))
    cost=(separation/POSITION_SCALE)**2+(rotation/ROTATION_SCALE)**2
    seen={excluded}
    choice=[]
    for i in np.argsort(cost,kind="stable"):
        if episode[i] in seen:
            continue
        seen.add(episode[i]); choice.append(int(i))
        if len(choice)==NEIGHBORS:
            return choice,float(np.sqrt(cost[i]))
    raise ValueError("fewer than twelve distinct training demonstrations for the task and view")


def score(scope, query, bank_records, bank_grid, train_features, queries, budget, omitting):
    episodes=np.asarray([r["episode"] for r in bank_records])
    output=[]
    for i,row in enumerate(query):
        excluded=row["episode"] if omitting else None
        allowed=episodes!=excluded
        static=bank_grid[allowed].all(axis=0)
        close, radius=neighbors((queries[0][i],queries[1][i]),train_features,episodes,excluded)
        estimate=bank_grid[close].all(axis=0)
        if radius>budget:
            estimate.fill(False)
        truth=scope[i]
        arms={name:dict(selected=int(mask.sum()),actual_pure=int((mask&truth).sum()),available=int(truth.sum()))
              for name,mask in (("task_static",static),("pose_neighbors",estimate))}
        output.append(dict(episode=row["episode"],frame=row["frame"],view=row["view"],task=row["task"],
                           scopes=arms,radius=radius,within_training_radius=radius<=budget))
    return output


def metrics(rows):
    result={}
    for route in ("task_static","pose_neighbors"):
        selected=sum(r["scopes"][route]["selected"] for r in rows)
        useful=sum(r["scopes"][route]["actual_pure"] for r in rows)
        available=sum(r["scopes"][route]["available"] for r in rows)
        result[route]=dict(selected=selected,actual_pure=useful,available=available,
                           precision=useful/selected if selected else None,recall=useful/available,
                           mean_selected_per_view=selected/len(rows),views_at_least_two=sum(r["scopes"][route]["selected"]>=2 for r in rows))
    return result


def run():
    assert os.environ.get("SLURM_JOB_ID") and not os.environ.get("CUDA_VISIBLE_DEVICES")
    target=BASE/f"CPU_{os.environ['SLURM_JOB_ID']}"
    target.mkdir()
    data,sources,label=load_rows()
    training,held=(data[k] for k in ("train","validation"))
    evaluated=defaultdict(list)
    limits={}
    for task in range(10):
        for view in VIEWS:
            groups=[]
            for src in (training,held):
                take=[i for i,r in enumerate(src["records"]) if r["task"]==task and r["view"]==view]
                assert take
                groups.append(([src["records"][i] for i in take],src["cells"][take],features(src["poses"][take])))
            a,ag,af=groups[0]
            e=np.asarray([r["episode"] for r in a])
            distance=[neighbors((af[0][i],af[1][i]),af,e,ep)[1] for i,ep in enumerate(e)]
            bound=float(np.quantile(distance,.95))
            limits[f"{task}:{view}"]=bound
            for split,(records,grid,feature) in zip(("train_leave_episode_out","validation"),groups,strict=True):
                evaluated[split].extend(score(grid,records,a,ag,af,feature,bound,split=="train_leave_episode_out"))
    model_file=target/"pose_bank.npz"
    np.savez_compressed(model_file,poses=training["poses"],cells=training["cells"],
                        episodes=[r["episode"] for r in training["records"]],
                        tasks=[r["task"] for r in training["records"]],views=[r["view"] for r in training["records"]])
    measurements={split:{view:metrics([r for r in rows if r["view"]==view]) for view in VIEWS}
                  for split,rows in evaluated.items()}
    proof=dict(utc=now(),job=os.environ["SLURM_JOB_ID"],label=label,original_clean_only=True,
              pose_scales=[POSITION_SCALE,ROTATION_SCALE],k_distinct_episodes=NEIGHBORS,resolved_limits=limits,
              original_policy_updates=0,new_scored_rollouts=0,shared_asset_writes=0,
              outcome_selected_views=False,pose_bank=str(model_file),pose_bank_sha256=sha(model_file),
              views={k:len(v) for k,v in evaluated.items()},measurements=measurements,rows=dict(evaluated),
              source_sha256={str(p):sha(p) for p in (SPLIT,SOURCE/"verified.json",Path(__file__))},parquet_lineage=sources)
    write(target/"completed.json",proof)
    print("CLEAN_POSE_SURFACE_PRIOR",measurements,flush=True)


if __name__ == "__main__":
    run()
