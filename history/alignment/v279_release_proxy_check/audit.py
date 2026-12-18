"""Check original robot release targets against independently registered object motion."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v128_clean_motion_prior.retrieval import read_episode
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v275_clean_placement_displacement import labels as actual
from v276_expert_release_waypoint import readout as release


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
RESULT = BASE / "verified.json"
MAX_ALIGNMENT_STEPS = 16


def matched_release(releases, item):
    frame = item["frame"]
    end = item["settled_frame"]
    possible = [r for r in releases if frame <= r <= end and end - r <= MAX_ALIGNMENT_STEPS]
    return possible[0] if len(possible) == 1 else None


def fixture():
    assert matched_release([5, 88, 130], dict(frame=80, settled_frame=101)) == 88
    assert matched_release([73, 119], dict(frame=70, settled_frame=101)) is None
    assert matched_release([85, 87], dict(frame=70, settled_frame=101)) is None


def freeze():
    fixture()
    assert not PLAN.exists()
    verified = read(actual.RESULT)
    slurm_done("7225786")
    assert verified["original_clean_only"] and verified["added_policy_rollouts"] == 0
    old = read(release.LABELS)
    assert old["original_clean_only"] and all(sha(f) == h for f, h in verified["sources"].items())
    files = (Path(__file__), BASE / "AUDIT_CPU.sbatch", actual.RESULT, actual.PLAN, release.LABELS, release.PLAN)
    p = dict(utc=now(), max_release_to_settled_frames=MAX_ALIGNMENT_STEPS, source_sha256={str(f):sha(f) for f in files},
                rule="at most one original sustained release between registered current and settled snapshots, settled within 16 steps",
                measures="episode-balanced Euclidean difference between expert gripper displacement and registered object displacement, and direction cosine",
                images_or_policy_for_fit=False, new_rollouts=0)
    p["identity_sha256"] = digest(p)
    write(PLAN,p)
    print(p["identity_sha256"],flush=True)


def run():
    from v6.data import Windows
    from v161_clean_placement_tracks.mine import releases

    fixture()
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in p["source_sha256"].items())
    truth = read(actual.RESULT)
    label = read(release.LABELS)
    apis = {s:Windows(s) for s in ("train","validation")}
    specs = {e["episode_index"]:e for api in apis.values() for e in api.episodes}
    outcomes = []
    for e in truth["records"]:
        if not e["candidates"]:
            continue
        ep = specs[e["episode"]]
        api = apis[e["split"]]
        assert (ep["split"], ep["task_index"]) == (e["split"], e["task"])
        file = api.root/f"data/chunk-000/episode_{e['episode']:06d}.parquet"
        assert sha(file) == label["parquet_sha256"][str(file)]
        state, action = read_episode(api,ep)
        events = list(releases(state,action))
        for item in e["candidates"]:
            r = matched_release(events,item)
            row = dict(episode=e["episode"], split=e["split"], task=e["task"], current=item["frame"],
                       settled=item["settled_frame"], object=item["object"], release=r)
            if r is not None:
                obj=np.asarray(item["displacement_world_m"])
                grip=state[r,:3].astype(np.float64) - state[item["frame"],:3]
                length=float(np.linalg.norm(grip))
                norm=float(np.linalg.norm(obj))
                assert norm>=.02
                cos=float(np.dot(grip,obj)/(length*norm)) if length>=1e-6 else None
                row.update(error_mm=1000*float(np.linalg.norm(grip-obj)),direction_cosine=cos,
                           target_mm=1000*norm,robot_motion_mm=1000*length,delta_frames=item["settled_frame"]-r)
            outcomes.append(row)

    def summary(rows):
        groups=defaultdict(list)
        for r in rows:
            if r["release"] is not None:
                groups[r["episode"]].append(r)
        valid=sum(len(v) for v in groups.values())
        error=cosine=None
        if groups:
            error=float(np.mean([np.mean([r["error_mm"] for r in v]) for v in groups.values()]))
            direction_groups=[[r["direction_cosine"] for r in v if r["direction_cosine"] is not None] for v in groups.values()]
            if any(direction_groups):
                cosine=float(np.mean([np.mean(v) for v in direction_groups if v]))
        return dict(windows=len(rows), matched_windows=valid, active_episodes=len(groups), error_mm=error,
                    direction_cosine=cosine)

    scopes={}
    for split in apis:
        relevant=[r for r in outcomes if r["split"]==split]
        scopes[split]=dict(all=summary(relevant), tasks={str(t):summary([r for r in relevant if r["task"]==t]) for t in range(10)})
    write(RESULT,dict(utc=now(),status="completed",plan=p["identity_sha256"],matched=scopes,rows=outcomes,
                      no_fitting=True,new_rollouts=0))
    print({k:v["all"] for k,v in scopes.items()},flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("stage",choices=("freeze","run"))
    freeze() if a.parse_args().stage=="freeze" else run()
