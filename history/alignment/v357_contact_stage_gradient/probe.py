"""Compare component conflict immediately before grasp and earlier in the same demonstration."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np

from v33.common import ROOT, allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v318_original_grasp_events import labels
from v331_current_spatial_edges import train
from v334_spatial_gradient_check import probe as clean_reference
from v355_action_component_gradient import probe as components


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
LEADS = (8, 32)
STAGES = (10000, 10750)
MATERIAL = -.02


def freeze():
    event_plan = labels.checked()
    old_path = labels.BASE / "verified.json"
    evidence = read(old_path)
    assert evidence["plan"] == event_plan["identity_sha256"]
    assert evidence["original_clean_only"] and evidence["no_policy_updates"]
    split_path = ROOT / "dataset_split_v3.json"
    episodes = {r["episode_index"]: r for r in read(split_path)["episodes"] if r["split"] == "train"}
    sets = {}
    sources = {str(p): sha(p) for p in (Path(__file__), BASE / "GPU.sbatch", BASE / "CPU.sbatch",
               labels.PLAN, old_path, split_path, train.PLAN, clean_reference.PLAN,
               components.PLAN, Path(components.__file__), components.BASE / "verified.json")}
    for path, h in evidence["sources"].items():
        assert sha(path) == h
        sources[path] = h
        result = read(path)
        task = result["task"]
        assert result["original_clean_only"] and result["policy_updates"] == result["new_rollouts"] == 0
        registered = {r["episode"]: r for r in event_plan["tasks"][str(task)]["records"]}
        candidates = []
        for row in result["rows"]:
            if row["split"] != "train":
                continue
            episode = episodes[row["episode"]]
            assert episode["task_index"] == task
            by_event = defaultdict(dict)
            for event in row["labels"]:
                if event["lead"] in LEADS:
                    assert event["contact_step"] - event["current"] == event["lead"]
                    by_event[event["contact_step"], event["target"]][event["lead"]] = event["current"]
            accepted = [(key, frames) for key, frames in sorted(by_event.items())
                        if set(frames) == set(LEADS) and max(frames.values()) + 8 <= episode["length"]]
            if accepted:
                (contact, target), frames = accepted[0]
                candidates.append(dict(episode=row["episode"], task=task, contact=contact, target=target,
                                       frames={str(lead): frames[lead] for lead in LEADS}))
        candidates.sort(key=lambda r: digest(["stage_matched_original_clean_grasp",r["episode"]]))
        selected = candidates[:2]
        assert len(selected) == 2
        for r in selected:
            info = registered[r["episode"]]
            assert info["split"] == "train"
            assets = [(info["original_parquet"], info["parquet_sha256"])]
            assets.extend((v["path"], v["sha256"]) for v in info["existing_videos"].values())
            for file, expected in assets:
                path = ROOT / file
                assert sha(path) == expected
                sources[str(path)] = expected
        sets[task] = selected
    assert set(sets) == set(range(10))
    rows = [r for task in sorted(sets) for r in sets[task]]
    assert len({r["episode"] for r in rows}) == 20
    plan = dict(utc=now(), rows=rows, stages=list(STAGES), leads=list(LEADS), original_clean_train_only=True,
                no_training=True, same_denoising_seeds_within_pair=True, material_cosine=MATERIAL,
                endpoints="first registered grasp with both leads; two hashed distinct training episodes per task",
                sources=sources)
    plan["identity_sha256"] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)
    print("LOCKED_SAME_GRASP_PAIRS", len(rows), flush=True)


def checked():
    plan = read(PLAN)
    assert plan["identity_sha256"] == digest({k: v for k, v in plan.items() if k != "identity_sha256"})
    assert all(sha(f) == h for f, h in plan["sources"].items())
    return plan


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v168_clean_object_motion_alignment.qualify import optimizer

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    report, old, model = checked(), clean_reference.checked(), train.checked()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    target = train.teacher_model()
    rt = screen.restore(out / "runtime", screen.checked())
    opt = optimizer(rt)
    params = [w for w in rt.e.transformer.parameters() if w.requires_grad]
    eps, = {group["eps"] for group in opt.param_groups}
    data = Windows("train")
    stages = [(STAGES[0], model["checkpoint"]["receipt"], read(model["anchor_plan"])),
              (STAGES[1], old["checkpoint"], model)]
    results = {}
    for step, receipt, parent in stages:
        assert load(receipt, rt, parent, opt)["step"] == step
        frozen = fingerprint(rt.model)
        variance = tuple(opt.state[w]["exp_avg_sq"] for w in params)
        rows = []
        for i, r in enumerate(report["rows"]):
            paired = {}
            for lead in report["leads"]:
                label = str(lead)
                spec = dict(episode_index=r["episode"], task_index=r["task"], frame=r["frames"][label], split="train")
                item = data.at(spec)
                assert item["split"] == "train" and item["action_mask"][:, :7].all()
                rt.train_mode()
                scored = components.inspect(rt, item, 30000 + i, target, params, variance, eps, old["weight"])
                paired[label] = dict(scored, label_gripper=item["actions"][:, 6].tolist())
            rows.append(dict(identity=r, pregrasp=paired))
            if len(rows) in (1, 10, 20):
                print("CONTACT_STAGE_GRADIENT_PAIRS", step, len(rows), flush=True)
        assert fingerprint(rt.model) == frozen and all(w.grad is None for w in rt.model.parameters())
        results[str(step)] = dict(checkpoint=receipt["sha256"], rows=rows)
    write(out / "completed.json", dict(utc=now(), plan=report["identity_sha256"],
          rows=results, node=node["NodeList"], optimizer_steps=0, plus_inputs=0, new_rollouts=0))


def audit(job):
    slurm_done(job)
    path = BASE / f"GPU_{job}/completed.json"
    spec, report = checked(), read(path)
    assert report["plan"] == spec["identity_sha256"] and report["optimizer_steps"] == report["plus_inputs"] == report["new_rollouts"] == 0
    assert set(report["rows"]) == set(map(str, STAGES))
    draws = np.random.default_rng(357).integers(0, 10, size=(10000, 10))
    summary = {}
    for stage, output in report["rows"].items():
        rows = output["rows"]
        assert [r["identity"] for r in rows] == spec["rows"]
        assert all(set(r["pregrasp"]) == set(map(str, LEADS)) for r in rows)
        errs = [p["relative_bf16_decomposition_error"] for r in rows for p in r["pregrasp"].values()]
        assert np.isfinite(errs).all()
        by_group = {}
        for axis in components.COMPONENTS[:3]:
            samples = np.array([[r["pregrasp"][str(lead)]["cosines"][axis]["after"] for lead in LEADS] for r in rows])
            assert samples.shape == (20, 2) and np.isfinite(samples).all()
            diffs = (samples[:, 0] - samples[:, 1]).reshape(10, 2).mean(1)
            interval = np.quantile(diffs[draws].mean(1), [.025,.975]).tolist()
            by_group[axis] = dict(mean_each_lead=samples.mean(0).tolist(), material_each_lead=(samples<MATERIAL).sum(0).tolist(),
                                 lead8_minus_lead32=float(diffs.mean()), clustered_95=interval)
        summary[stage] = dict(max_relative_decomposition_error=max(errs), axis=by_group)
    dest = BASE / "verified.json"
    assert not dest.exists()
    write(dest, dict(utc=now(), source_sha256=sha(path), leads=list(LEADS), original_clean_only=True,
          same_episode_pairs=20, results=summary, training_updates=0, additional_rollouts=0))
    print(summary, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "audit"))
    parser.add_argument("args", nargs="*")
    args = parser.parse_args()
    {"freeze": freeze, "run": run, "audit": audit}[args.stage](*args.args)
