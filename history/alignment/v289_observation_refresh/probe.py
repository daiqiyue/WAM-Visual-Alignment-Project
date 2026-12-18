"""Measure the effect of refreshing observations halfway through a native action plan."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v229_wrist_depth_policy import prepare as matched


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
METHODS = ("native_tail", "stale_new_seed_tail", "refresh_same_seed", "refresh_next_seed")


def score(predictions, target, mask):
    assert predictions.shape == (4, 4, 7) and target.shape == mask.shape == (4, 7)
    valid = mask[:, :6]
    assert valid.all() and np.isfinite(predictions).all() and np.isfinite(target).all()
    continuous = np.abs(predictions[:, :, :6] - target[:, :6])
    grip = (predictions[:, :, 6] > 0) != (target[:, 6] > 0)
    return {k: dict(mae=float(continuous[i].mean()), grip_mismatch=int(grip[i].sum()))
            for i, k in enumerate(METHODS)}


def freeze():
    assert not PLAN.exists()
    prior = matched.checked()
    assert prior["checkpoint"]["step"] == 10000 and prior["original_clean_only"]
    anchor = matched.NATIVE / "initial.json"
    assert len(prior["validation_indices"]) == len(read(anchor)["action_windows"]) == 142
    g = np.zeros((4, 4, 7))
    g[1, :, 0] = .3
    g[2, :2, 6] = 1
    test = score(g, g[0], np.ones((4, 7), dtype=bool))
    assert test[METHODS[0]]["mae"] == 0 and np.isclose(test[METHODS[1]]["mae"], .05)
    assert test[METHODS[2]]["grip_mismatch"] == 2
    files = (Path(__file__),BASE/"PROBE_GPU.sbatch",BASE/"AUDIT_CPU.sbatch",matched.PLAN,anchor,
             ROOT/"dataset_split_v3.json",ROOT/"alignment/v3/data.py",Path(prior["anchor_plan"]))
    p = dict(utc=now(), checkpoint=prior["checkpoint"], checkpoint_plan=prior["anchor_plan"],
             clean_validation_only=True, indices=prior["validation_indices"], same_observation_seed_offset=1,
             horizon_original=8, refresh_offset=4, seed_base=168000, variants=METHODS,
             primary="last-four continuous MAE on the same demonstration states; episode-macro paired interval",
             scope="The current t+4 observation is used only as a new plan at t+4. Expert states/actions are not policy rollouts.",
             secondary="gripper disagreement with the recorded expert labels; separate gripper-transition windows",
             no_plus_inputs=True, shared_writes=0, sources={str(f):sha(f) for f in files})
    p["identity_sha256"] = digest(p)
    write(PLAN,p)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k != "identity_sha256"})
    assert p["clean_validation_only"] and p["no_plus_inputs"] and p["shared_writes"] == 0
    assert all(sha(f)==h for f,h in p["sources"].items())
    return p


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v124_future_noise_medoid.consensus import normalized_actions
    from v218_proprio_memory_projection.screen import losses

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    job = os.environ["SLURM_JOB_ID"]
    out = BASE / f"GPU_{job}"
    out.mkdir()
    rt = screen.restore(out/"runtime",screen.checked())
    point = p["checkpoint"]
    assert load(point["receipt"],rt,read(p["checkpoint_plan"]))["step"] == 10000
    assert point["fingerprint"] == fingerprint(rt.model) and rt.teacher is None
    rt.model.eval()
    labels = Windows("validation")
    currents, timings = [], []
    parent = read(matched.NATIVE/"initial.json")["action_windows"]
    step = p["refresh_offset"]

    def action(observation, seed):
        torch.cuda.synchronize()
        start = perf_counter()
        block = rt.predict_action(observation,seed)
        torch.cuda.synchronize()
        timings.append(perf_counter()-start)
        return block

    with torch.no_grad():
        for entry,index in zip(parent,p["indices"],strict=True):
            spec = labels.spec(index)
            item = labels.at(spec)
            next_item = labels.at(dict(spec,frame=spec["frame"]+step))
            assert item["split"] == next_item["split"] == "validation"
            np.testing.assert_array_equal(item["actions"][step:],next_item["actions"][:step])
            np.testing.assert_array_equal(item["action_mask"][step:],next_item["action_mask"][:step])
            seed = p["seed_base"] + index
            alternate = seed + p["same_observation_seed_offset"]
            original = action(item["current"],seed)
            mae, first_four = losses(rt,original,item)
            assert dict(key=item["key"],mae=mae,first_four=first_four) == entry
            old_noise = action(item["current"],alternate)
            new_image = action(next_item["current"],seed)
            new_both = action(next_item["current"],alternate)
            commands = np.stack((original[step:],old_noise[step:],new_image[:step],new_both[:step]))
            pred = normalized_actions(commands,rt.adapter.stats)
            expert = item["actions"][:, :7]
            valid = item["action_mask"][:, :7].astype(bool)
            errors = score(pred,expert[step:],valid[step:])
            currents.append(dict(window=spec,key=item["key"],new_key=next_item["key"],seeds=[seed,alternate],
                                 old=entry,physical=commands.tolist(),normalized=pred.tolist(),
                                 targets=expert.tolist(),valid=valid.tolist(),metrics=errors))
            if len(currents)%20 == 0:
                print("OBSERVATION_REFRESH_WINDOWS",len(currents),flush=True)
    assert fingerprint(rt.model) == point["fingerprint"]
    write(out/"completed.json",dict(utc=now(),plan=p["identity_sha256"],job=job,node=node["NodeList"],
          checkpoint=point["receipt"]["sha256"],matched_native=len(currents),rows=currents,
          latency_seconds_median=float(np.median(timings)),new_optimizer_updates=0,new_scored_rollouts=0))


def summarize(rows):
    group = defaultdict(list)
    for r in rows:
        group[r["window"]["episode_index"]].append(r)
    arrays = {key:np.asarray([np.mean([r["metrics"][key]["mae"] for r in q]) for q in group.values()]) for key in METHODS}
    draws = np.random.default_rng(289).integers(0,len(group),(10000,len(group)))
    paired = {}
    for method in METHODS[1:]:
        comparisons = (METHODS[0],METHODS[1]) if method in METHODS[2:] else (METHODS[0],)
        paired[method] = {k:np.quantile((arrays[method]-arrays[k])[draws].mean(axis=1),[.025,.975]).tolist() for k in comparisons}
    return dict(windows=len(rows),episodes=len(group),mae={k:float(a.mean()) for k,a in arrays.items()},
                gripper_mismatch={k:sum(r["metrics"][k]["grip_mismatch"] for r in rows) for k in METHODS},paired_mae_diff_95=paired)


def audit(job):
    from v6.data import Windows
    from v124_future_noise_medoid.consensus import normalized_actions

    slurm_done(job)
    p = checked()
    src = BASE / f"GPU_{job}/completed.json"
    raw = read(src)
    assert raw["plan"] == p["identity_sha256"] and raw["checkpoint"] == p["checkpoint"]["receipt"]["sha256"]
    assert raw["new_optimizer_updates"] == raw["new_scored_rollouts"] == 0 and raw["matched_native"] == 142
    labels = Windows("validation")
    prior = read(matched.NATIVE/"initial.json")["action_windows"]
    transitions = []
    for r,index,parent in zip(raw["rows"],p["indices"],prior,strict=True):
        assert r["window"] == labels.spec(index) and r["old"] == parent and r["key"] == parent["key"]
        assert r["seeds"] == [p["seed_base"]+index,p["seed_base"]+index+1]
        a = labels.get(index)
        np.testing.assert_array_equal(r["targets"],a["actions"][:, :7])
        np.testing.assert_array_equal(r["valid"],a["action_mask"][:, :7].astype(bool))
        difference = np.abs(normalized_actions(np.asarray(r["physical"]),labels.stats) - r["normalized"])
        assert difference.max() < 1e-12
        result = score(np.asarray(r["normalized"]),a["actions"][4:,:7],a["action_mask"][4:,:7].astype(bool))
        assert result == r["metrics"]
        if np.any(np.diff(a["actions"][3:8,6] > 0)):
            transitions.append(r)
    overall = summarize(raw["rows"])
    assert overall["windows"] == 142 and overall["episodes"] == 71
    by_change = summarize(transitions) if transitions else None
    dest = BASE / "verified.json"
    assert not dest.exists()
    write(dest,dict(utc=now(),plan=p["identity_sha256"],source_sha256=sha(src),overall=overall,
          expert_gripper_transition=by_change,median_forward_seconds=raw["latency_seconds_median"],
          clean_validation_only=True,new_scored_rollouts=0,new_optimizer_updates=0))
    print(overall,by_change,flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","run","audit"))
    cli.add_argument("job",nargs="?")
    args = cli.parse_args()
    {"freeze":freeze,"run":run,"audit":lambda:audit(args.job)}[args.stage]()
