"""Measure command response on registered original clean held-cup trajectories."""
import json
from math import dist
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"xyz_oracle"))
from run import TARGET, filehash

NOMINAL_CARTESIAN = .05


def read(path):
    return json.loads(Path(path).read_bytes())


def collect():
    old = read(HERE.parent/"transfer_lock.json")
    source, = [Path(p) for p in old["sources"] if p.endswith("/input_lock.json")]
    assert filehash(source) == old["sources"][str(source)]
    bank_root, = (HERE.parents[1]/"scene_visual").glob("bank_*")
    plan = read(source)
    assert plan["plus_training_inputs"] == 0
    records = plan["cases"]["train"].values()
    tests = {r["episode"] for r in plan["cases"]["validation"].values()}
    rows = []
    checksums = {str(source):filehash(source)}
    pose_limits_cm = []
    for task in (0,1):
        root = bank_root/f"task_{task}"
        proof = read(root/"verified.json")
        arrays = root/"library.npz"
        checksums[str(arrays)] = filehash(arrays)
        assert checksums[str(arrays)] == proof["bank"]
        timeline = {}
        for r in records:
            if r["task"] == task and r["goal"] == TARGET:
                assert r["episode"] in proof["train_ids"] and r["episode"] not in tests
                timeline.setdefault(r["episode"],{})[r["lead"]] = r
        with np.load(arrays,allow_pickle=False) as data:
            for episode,phases in sorted(timeline.items()):
                commands = data[f"e{episode}_cmd"]
                hands = data[f"e{episode}_pose"]
                for r in phases.values():
                    pose_limits_cm.append(100*dist(r["hand"][:3],hands[r["frame"],:3]))
                    assert pose_limits_cm[-1] < .1
                for first,last in ((16,8),(8,0),(16,0)):
                    if first not in phases or last not in phases:
                        continue
                    a,b = phases[first],phases[last]
                    assert a["phase"] == b["phase"]
                    begin,end = a["frame"],b["frame"]
                    assert end-begin==first-last and begin>=0 and end<=len(commands)
                    chunk = commands[begin:end]
                    assert np.isfinite(chunk).all()
                    if not (chunk[:,6]>0).all():
                        continue
                    xy = chunk[:,:2].sum(axis=0)
                    receiver = np.array(b["receiver"][:2])-a["receiver"][:2]
                    mug = np.array(b["xyz"][:2])-a["xyz"][:2]
                    hand = np.array(b["hand"][:2])-a["hand"][:2]
                    rows.append(dict(task=task,episode=episode,first=first,last=last,
                                     command=xy.tolist(),mug_delta=mug.tolist(),hand_delta=hand.tolist(),
                                     plate_delta=receiver.tolist(),horizon=end-begin))
    assert rows
    return rows,checksums,max(pose_limits_cm)


def response(rows):
    result = []
    for target in (0,1):
        fit = [r for r in rows if r["task"] != target and r["horizon"] == 8]
        x = np.array([r["command"] for r in fit])
        y = np.array([r["mug_delta"] for r in fit])
        calibration = float(np.clip(np.sum(x*y)/np.sum(x*x),0,NOMINAL_CARTESIAN))
        for horizon in (8,16):
            test = [r for r in rows if r["task"] == target and r["horizon"] == horizon]
            if not test:
                continue
            records = []
            for r in test:
                pred = np.asarray(r["command"])
                measured = r["mug_delta"]
                records.append(dict(episode=r["episode"],zero=dist([0,0],measured),
                                    nominal=dist(NOMINAL_CARTESIAN*pred,measured),
                                    calibrated=dist(calibration*pred,measured),
                                    hand=dist(r["hand_delta"],measured)))
            keys = ("zero","nominal","calibrated","hand")
            per_episode = {e:{key:np.mean([r[key] for r in records if r["episode"]==e]) for key in keys}
                           for e in {r["episode"] for r in records}}
            cm = {key:float(np.mean([v[key] for v in per_episode.values()])*100) for key in keys}
            result.append(dict(task=target,horizon=horizon,source_episodes=len({r["episode"] for r in fit}),
                               eval_episodes=len(per_episode),rows=len(records),
                               coefficient_m_per_unit=calibration,mean_mug_motion_error_cm=cm))
    return result


if __name__ == "__main__":
    evidence,checksums,alignment_error = collect()
    info = dict(sources=checksums,registration_max_xyzeef_cm=alignment_error,
                nominal_cartesian_scale=NOMINAL_CARTESIAN,fit_task_is_excluded=True,
                just_original_clean_training_episodes=True,plus_inputs=0,
                comparisons=response(evidence),rows=evidence)
    with (HERE/"clean_motion.json").open("x") as out:
        json.dump(info,out,indent=2,allow_nan=False)
    print(json.dumps(info["comparisons"],indent=2))
