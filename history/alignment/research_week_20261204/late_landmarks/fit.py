"""Score original and late-trained landmark heads on the same clean observations."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from ..local_grasp_likelihood.geometry import fit, predict, target_density
from ..residual_goal_readout import extract as goal
from ..scene_visual.vision import features
from .extract import HERE, LOCK, locked

ARMS = ("initial_image","current_image_initial_head","current_image_late_head","prior")


def load(task, plan):
    matches = [p for p in HERE.glob(f"task_{task}_GPU_*/verified.json") if read(p)["lock"] == sha(LOCK)]
    receipt, = matches
    proof = read(receipt)
    assert proof["plus_training_inputs"] == 0 and proof["task"] == task
    assert all(sha(receipt.with_name(name)) == h for name,h in proof["assets"].items())
    rows = read(receipt.with_name("rows.json"))
    expected = {(r["episode"],r["split"],s):v[0] for r in plan["records"][str(task)] for s,v in r["stages"].items()}
    assert { (r["episode"],r["split"],r["stage"]):r["frame"] for r in rows} == expected and len(rows)==len(expected)
    with np.load(receipt.with_name("grids.npz"),allow_pickle=False) as data:
        grids = data["grids"]
    assert grids.shape == (len(rows),2,14,14,32) and np.isfinite(grids).all()
    return rows,grids,receipt


def fit_task(task, rows, grids, geometry, original, initial):
    models = {}
    results = []
    for index,item in enumerate(original):
        role = item["name"]
        if item["fixed"]:
            continue
        train = [i for i,row in enumerate(rows) if row["split"]=="train" and role in row["targets"]]
        val = [i for i,row in enumerate(rows) if row["split"]=="validation" and role in row["targets"]]
        if not val:
            continue
        points = np.asarray(item["points"])
        def design(i):
            return features(grids[i].astype(np.float32), np.array(rows[i]["pose"]), geometry, points)
        learned=None
        episode_count = len({rows[i]["episode"] for i in train})
        if episode_count >= 3:
            xy = np.asarray([rows[i]["targets"][role] for i in train])
            y = target_density(points,xy)
            prior = y.mean(axis=0)
            learned = fit(np.stack([design(i) for i in train]),y,prior)
            models[role] = dict(geometry=points.tolist(),learner=learned,prior=prior.tolist(),
                                training_episodes=episode_count,training_frames=len(train))
        for i in val:
            row = rows[i]
            first = initial[str(row["episode"])]
            assert first["task"]==task
            actual = np.array(row["targets"][role])
            x = design(i)
            location = predict(x,np.asarray(item["prior"]),item["dino"])@points
            estimate = location if learned is None else predict(x,prior,learned)@points
            choices = (np.array(first["dino"][index]),location,estimate,np.array(item["prior"])@points)
            xy_errors = {a:float(np.linalg.norm(c[:2]-actual[:2])) for a,c in zip(ARMS,choices,strict=True)}
            out = np.maximum(np.maximum(points[:,:2].min(axis=0)-actual[:2],actual[:2]-points[:,:2].max(axis=0)),0)
            results.append(dict(task=task,role=role,episode=row["episode"],stage=row["stage"],frame=row["frame"],
                                target=actual.tolist(),errors_m=xy_errors,outside_grid_m=float(np.linalg.norm(out)),
                                trained=learned is not None,estimates={a:p.tolist() for a,p in zip(ARMS,choices,strict=True)}))
    return models,results


def metrics(results):
    if not results:
        return None
    episodes = defaultdict(list)
    for r in results:
        episodes[r["episode"]].append(r)
    report = {}
    for arm in ARMS:
        grouped = [np.array([r["errors_m"][arm] for r in episode]) for episode in episodes.values()]
        report[arm] = dict(mean_cm=100*float(np.mean([e.mean() for e in grouped])),
                           within_two_cm=float(np.mean([(e<=.02).mean() for e in grouped])))
    return dict(episodes=len(episodes), targets=len(results), outside_grid=sum(r["outside_grid_m"]>0 for r in results),
                untrained_targets=sum(not r["trained"] for r in results), estimates=report)


def run(tasks,out):
    from ..grasp_offset_transfer.visual_fit import load_calibration

    plan=locked()
    calibration=load_calibration()
    original,initial=read(goal.SCENE),read(goal.KNOWN_VALIDATION)
    all_results,all_heads,sources = [],{},{}
    out.mkdir()
    for task in tasks:
        rows,grids,receipt=load(task,plan)
        all_heads[str(task)],result = fit_task(task,rows,grids,calibration[task],original[str(task)],initial)
        all_results.extend(result)
        sources[str(receipt)]=sha(receipt)
    table = {name:metrics([r for r in all_results if name=="all" or r["stage"]==name]) for name in ("all","early","partial")}
    if table["partial"] and table["all"]:
        p,a=table["partial"]["estimates"],table["all"]["estimates"]
        gate = all(p[k]["mean_cm"]-p[ARMS[2]]["mean_cm"]>=.2 and a[k]["mean_cm"]>=a[ARMS[2]]["mean_cm"]
                   for k in ARMS[:2])
    else:
        gate=False
    write(out/"models.json",all_heads)
    write(out/"validation.json",all_results)
    write(out/"verified.json",dict(lock=sha(LOCK),tasks=tasks,sources=sources,
          leaderboard=table,passed_full_gate=len(tasks)==10 and bool(gate),
          validation_sha256=sha(out/"validation.json"),models_sha256=sha(out/"models.json"),
          plus_training_inputs=0,policy_rollouts=0))
    print(table,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("tasks",type=int,nargs="+")
    a=p.parse_args()
    run(a.tasks,a.out)
