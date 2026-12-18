"""Measure how a clean-trained target correction relates to expert commands."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v182_joint_object_localization.probe import predict, ridge, weight_by_episode
from v227_clean_metric_geometry.depth import read
from v320_contact_lead_visual_probe import probe


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
WRIST = 1
COMMANDS = 4
PENALTY = .7
FOLDS = 5
ARMS = ("proprio_time", "oracle_target_delta", "native_target_delta", "dino_target_delta")


def freeze():
    upstream = probe.checked()
    validated = probe.BASE / "verified.json"
    proof = read(validated)
    assert proof["record"] == upstream["identity_sha256"] and proof["fit_clean_only"]
    labels = probe.labels.checked()
    inputs = {}
    for t, original in labels["tasks"].items():
        records = {r["episode"]: r for r in original["records"]}
        inputs[t] = {}
        for row in upstream["tasks"][t]["samples"]:
            ep = row["episode"]
            known = records[ep]
            assert (known["split"], known["raw_demo"]) == (row["split"], row["raw_demo"])
            inputs[t][str(ep)] = (known["source_input"], known["source_input_sha256"])
    files = (Path(__file__), BASE/"CPU.sbatch", validated, probe.PLAN, probe.labels.PLAN)
    plan = dict(utc=now(), features=proof["sources"], cached_actions=inputs,
                measurement="held-out episode four-step translational MAE in raw expert command units",
                selection="fixed first registered grasp -16, wrist body projection in frame, four consecutive raw actions available",
                teacher_inputs="true wrist target only in the marked oracle; actual deployable inputs never include raw future labels",
                folds=FOLDS, penalty=PENALTY, arms=ARMS, original_clean_only=True,
                sources={str(f): sha(f) for f in files})
    plan["identity_sha256"] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)


def command(row, record):
    path, identity = record
    path = ROOT/path
    assert sha(path) == identity
    frame = row["frame"]
    wanted = np.arange(frame, frame+COMMANDS)
    with np.load(path, allow_pickle=False) as trace:
        frames = trace["raw_frames"]
        action = trace["expert_actions"]
        assert action.shape == (len(frames), 7) and np.all(np.diff(frames) > 0)
        found = np.searchsorted(frames, wanted)
        if found[-1] == len(frames) or not np.array_equal(frames[found], wanted):
            return None
        observed = action[found, :3]
        assert np.isfinite(observed).all()
        return observed.reshape(-1).astype(float)


def stacked(base, visual, target, expert, valid):
    train = np.flatnonzero(~valid)
    held = np.flatnonzero(valid)
    n = len(train)
    assert n >= 15 and len(held) >= 2
    rng = np.random.default_rng(322)
    folds = np.array_split(rng.permutation(train), FOLDS)
    pairs = [(np.setdiff1d(train, fold), fold) for fold in folds] + [(train, held)]
    # No action or coordinate target from the scored row can fit its predicted location.
    estimates = {}
    for arm, design in {"proprio_time": base, **visual}.items():
        xy = np.full_like(target, np.nan)
        for fit_idx, score_idx in pairs:
            assert not np.intersect1d(fit_idx, score_idx).size and np.all(~valid[fit_idx])
            model = ridge(design[fit_idx], target[fit_idx], weight_by_episode(fit_idx), PENALTY)
            xy[score_idx] = predict(design[score_idx], model).clip(0, 1)
        assert np.isfinite(xy).all()
        estimates[arm] = xy
    prior = estimates["proprio_time"]
    correction = (target-prior, estimates["memory"]-prior, estimates["dino"]-prior)
    actions = {}
    for name, design in zip(ARMS, (base, *[np.c_[base, delta] for delta in correction]), strict=True):
        fit = ridge(design[train], expert[train], weight_by_episode(train), PENALTY)
        actions[name] = np.abs(predict(design[held], fit)-expert[held]).reshape(-1,COMMANDS,3)
    return estimates, actions


def run():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k,v in p.items() if k != "identity_sha256"})
    assert all(sha(f)==h for f,h in {**p["sources"], **p["features"]}.items())
    original = probe.checked()
    scopes, recorded, skipped = {}, [], []
    for source in p["features"]:
        features = read(source)
        assert features["plan"] == original["identity_sha256"] and features["action_reader_exact"]
        for task, rows in features["tasks"].items():
            entries, samples, expert = [], [], []
            for r in rows:
                s = r["sample"]
                commands = command(s, p["cached_actions"][task][str(s["episode"])]) if s["views"][WRIST]["in_frame"] else None
                if commands is None:
                    skipped.append(dict(task=task, episode=s["episode"], split=s["split"], frame=s["frame"],
                                        reason="missing_contiguous_commands" if s["views"][WRIST]["in_frame"] else "out_of_frame"))
                else:
                    entries.append(r)
                    samples.append(s)
                    expert.append(commands)
            assert len({r["episode"] for r in samples}) == len(samples)
            target = np.asarray([r["views"][WRIST]["pixel_128"] for r in samples])/128
            base = np.asarray([r["proprio_time"] for r in entries])
            visual = {a: np.c_[base, [r[a][WRIST] for r in entries]] for a in ("memory", "dino")}
            valid = np.array([r["split"] == "validation" for r in samples])
            y, errors = stacked(base, visual, target, np.asarray(expert), valid)
            held = np.flatnonzero(valid)
            scopes[task] = dict(train=int((~valid).sum()), validation=len(held))
            for i, row in enumerate(held):
                recorded.append(dict(task=task, episode=samples[row]["episode"], frame=samples[row]["frame"],
                    location_px={a:float(np.linalg.norm((pred[row]-target[row])*128)) for a,pred in y.items()},
                    action_mae={a:float(e[i].mean()) for a,e in errors.items()},
                    first_action_mae={a:float(e[i,0].mean()) for a,e in errors.items()}))
    assert len(scopes) == 10 and len(recorded) == sum(s["validation"] for s in scopes.values())
    assert len(recorded) == len({r["episode"] for r in recorded})
    outcomes = defaultdict(dict)
    for key in ("action_mae", "first_action_mae", "location_px"):
        baseline = np.asarray([r[key]["proprio_time"] for r in recorded])
        by_task = np.array([int(r["task"]) for r in recorded])
        draws = np.random.default_rng(322).integers(0, 10, (10000, 10))
        for arm in recorded[0][key]:
            obs = np.asarray([r[key][arm] for r in recorded])
            difference = obs-baseline
            means = np.array([difference[by_task == t].mean() for t in range(10)])
            outcomes[key][arm] = dict(mean=float(obs.mean()), episode_wins=int((difference<0).sum()),
                task_equal_delta=float(means.mean()), task_bootstrap_95=np.quantile(means[draws].mean(axis=1), [.025,.975]).tolist())
    output = BASE / "verified.json"
    assert not output.exists()
    write(output, dict(utc=now(), plan=p["identity_sha256"], only_original_clean=True,
                       new_policy_updates=0, new_rollouts=0, scopes=scopes, skipped=skipped,
                       summary=outcomes, rows=recorded))
    print("ACTION_RELEVANCE", scopes, dict(outcomes), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    {"freeze": freeze, "run": run}[parser.parse_args().stage]()
