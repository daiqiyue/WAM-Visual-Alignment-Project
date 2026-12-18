"""Fit bounded spatial detail corrections entirely on original clean RGB and proprioception."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
import torch

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v375_current_spatial_envelope.spatial import POSITIONS
from v378_state_conditioned_memory import condition
from v380_multiband_state_memory import operators as bands, screen as pose_screen

from . import operators


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
ARMS = ("native", "pose_only", "detail_only", "pose_and_detail")


def freeze():
    assert not PLAN.exists()
    operators.fixture()
    earlier, proof = pose_screen.checked(), read(pose_screen.BASE / "verified.json")
    assert earlier["identity_sha256"] == proof["plan"]
    old = pose_screen.BASE / f"GPU_{proof['job']}" / "completed.json"
    assert sha(old) == proof["source_sha256"] and sha(proof["fit"]) == proof["fit_sha256"]
    files = (Path(__file__), Path(operators.__file__), BASE / "GPU.sbatch", BASE / "AUDIT.sbatch",
             pose_screen.PLAN, pose_screen.BASE / "verified.json", old, Path(bands.__file__))
    plan = dict(utc=now(), checkpoint=earlier["checkpoint"], groups=earlier["groups"],
                validation=earlier["validation"], pose_bank=proof["fit"], pose_sha256=proof["fit_sha256"],
                action_reference=str(old), clean_limit=earlier["clean_limit"], rank=operators.RANK,
                channel_basis_sample="one window per fit episode; cycle over four by episode index; task-balanced covariance",
                calibration="per task, reader, camera and 2x2 tile; 95th percentile of calibration episode maxima",
                arms=ARMS, original_clean_only=True, optimizer_updates=0, plus_inputs=0,
                sources={str(f):sha(f) for f in files})
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print("LOCKED_CLEAN_PATCH_DETAIL", plan["identity_sha256"], flush=True)


def checked():
    plan = read(PLAN)
    assert digest({k:v for k,v in plan.items() if k != "identity_sha256"}) == plan["identity_sha256"]
    assert all(sha(path)==value for path,value in plan["sources"].items())
    assert plan["original_clean_only"] and plan["optimizer_updates"]==plan["plus_inputs"]==0
    return plan


def original_observation(data, task, group, episode, frame):
    item = data.at(dict(episode_index=episode, frame=frame, task_index=int(task), split="train"))
    obs = item["current"]
    assert item["split"] == "train" and obs.instruction == group["instruction"]
    return obs


def fit(rt, plan, spatial, indices, pose_bank):
    from v6.data import Windows
    from v273_wrist_region_action_causality import diagnose as native

    data = Windows("train")
    omega = torch.randn(2048, operators.SKETCH_COLUMNS, generator=torch.Generator().manual_seed(384)).cuda()
    sketch = torch.zeros(8, 2, 2048, operators.SKETCH_COLUMNS, device="cuda")
    basis_episodes = []
    for task, group in plan["groups"].items():
        eligible = [row for row in group["episodes"] if row["role"] == "fit"]
        for row in eligible:
            episode = row["episode"]
            frame = row["frames"][episode % 4]
            obs = original_observation(data, task, group, episode, frame)
            memory = native.memory(rt, obs, 375000 + episode*4096 + frame)
            sketch.add_(operators.sample_covariance(memory, spatial, indices, omega), alpha=1/len(eligible))
            basis_episodes.append(episode)
    assert len(set(basis_episodes)) == 234
    axes = operators.axes_from_sketch(sketch)
    torch.testing.assert_close(axes.transpose(-1, -2) @ axes, torch.eye(operators.RANK, device="cuda").expand(8,2,-1,-1),
                               rtol=0, atol=2e-5)
    bank = {}
    for task, group in plan["groups"].items():
        features, states = defaultdict(list), defaultdict(list)
        for row in group["episodes"]:
            current, poses = [], []
            episode = row["episode"]
            for frame in row["frames"]:
                obs = original_observation(data, task, group, episode, frame)
                seed = 375000 + episode*4096 + frame
                memory = native.memory(rt, obs, seed)
                current.append(operators.coefficients(memory, spatial, indices, axes))
                poses.append(obs.proprio)
            features[row["role"]].append(torch.stack(current))
            states[row["role"]].append(torch.as_tensor(np.asarray(poses), device=axes.device))
        name = group["instruction"]
        bank[name] = operators.fit(pose_bank[name], torch.cat(states["fit"]), torch.cat(features["fit"]),
                                   torch.stack(states["calibrate"]), torch.stack(features["calibrate"]))
        print("CLEAN_PATCH_DETAIL_TASK", task, len(features["fit"]), len(features["calibrate"]), flush=True)
    coverage = data.coverage_report()
    assert coverage["unique_episodes"] == 308 and coverage["unique_windows"] == 1232
    return bank, axes, coverage, basis_episodes


def variants(memory, obs, modes, indices, pose, patch_detail, axes):
    from v375_current_spatial_envelope import spatial

    anchor, counts, pose_supported = bands.transform(memory, modes, spatial.project(memory, modes), pose, obs.proprio)
    value = operators.coefficients(memory, modes, indices, axes)
    state = torch.as_tensor(obs.proprio, device=modes.device)
    change, tiles, supported = operators.correction(value, patch_detail, state, modes)
    assert supported == pose_supported
    arms = dict(zip(ARMS, (memory, anchor, operators.apply(memory, change, indices, axes),
                           operators.apply(anchor, change, indices, axes)), strict=True))
    return arms, dict(pose_bands=counts, active_tiles=tiles, state_supported=supported)


def validate(rt, plan, modes, indices, pose, bank, axes):
    from v6.data import Windows
    from v218_proprio_memory_projection.screen import losses
    from v273_wrist_region_action_causality import diagnose as native

    data = Windows("validation")
    known = {r["index"]:r for r in read(plan["action_reference"])["rows"]}
    rows = []
    for i in plan["validation"]:
        item = data.get(i)
        assert item["split"] == "validation" and item["episode_index"] == known[i]["episode"]
        obs, seed = item["current"], 168000+i
        memory = native.memory(rt, obs, seed)
        inputs, support = variants(memory, obs, modes, indices, pose[obs.instruction], bank[obs.instruction], axes)
        actions = {}
        for k,v in inputs.items():
            if id(v) not in actions:
                actions[id(v)] = native.action(rt, obs, seed, v)
        values = {k: actions[id(v)] for k,v in inputs.items()}
        errors = {k:losses(rt, v, item) for k,v in values.items()}
        for reference, mode in (("native", "native"), ("pose_only", "all_bands")):
            np.testing.assert_allclose(errors[reference], known[i]["errors"][mode], atol=1e-9, rtol=2e-6)
        rows.append(dict(index=i, episode=item["episode_index"], task=item["task_index"], errors=errors,
                         support=support, changed_from_pose=not np.array_equal(values["pose_and_detail"], values["pose_only"])))
    assert data.coverage_report()["unique_episodes"] == 71
    return rows


def asset(path, device):
    with np.load(path, allow_pickle=False) as arrays:
        axes = torch.as_tensor(arrays["axes"], device=device)
        labels = arrays["instructions"].tolist()
        bank = {label:{} for label in labels}
        for key in arrays.files:
            if key not in ("axes", "instructions"):
                index, label = key.split("_", 1)
                bank[labels[int(index)]][label] = torch.as_tensor(arrays[key], device=device)
    return bank, axes


@torch.no_grad()
def run():
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint

    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan, spec = checked(), gallery.checked()
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rt = native.restored(out, plan, spec["source_checkpoint"], spec)
    stamp = FrozenCheckpointFingerprint()
    before = stamp(rt.model)
    assert before == spec["source_checkpoint"]["fingerprint"]
    rt.model.eval().requires_grad_(False)
    assert sha(plan["pose_bank"]) == plan["pose_sha256"]
    pose = condition.load(plan["pose_bank"], "cuda")
    modes, indices = bands.basis("cuda"), POSITIONS.cuda().reshape(-1)
    bank, axes, coverage, episodes = fit(rt, plan, modes, indices, pose)
    path = out / "patch_detail_bank.npz"
    np.savez_compressed(path, axes=axes.cpu().numpy(), **condition.array_dict(bank))
    identity = sha(path)
    reconstructed, restored_axes = asset(path, "cuda")
    assert torch.equal(restored_axes, axes)
    assert all(torch.equal(value, reconstructed[k][f]) for k,r in bank.items() for f,value in r.items())
    del bank
    write(out/"fit_completed.json", dict(path=str(path), sha256=identity, bytes=path.stat().st_size,
                                          plan=plan["identity_sha256"], coverage=coverage, basis_episodes=episodes,
                                          plus_inputs=0, validation_inputs=0, optimizer_updates=0))
    rows = validate(rt, plan, modes, indices, pose, reconstructed, restored_axes)
    assert before == stamp(rt.model) and sha(path) == identity
    write(out/"completed.json", dict(utc=now(), node=node["NodeList"], plan=plan["identity_sha256"], fit_sha256=identity,
                                     frozen=True, rows=rows, plus_inputs=0, optimizer_updates=0))


def audit(job):
    slurm_done(job)
    plan = checked()
    root = BASE / f"GPU_{job}"
    source = root / "completed.json"
    raw, fit = read(source), read(root / "fit_completed.json")
    assert raw["plan"] == fit["plan"] == plan["identity_sha256"] and raw["frozen"]
    assert fit["sha256"] == raw["fit_sha256"] == sha(fit["path"])
    assert fit["plus_inputs"] == fit["validation_inputs"] == fit["optimizer_updates"] == raw["plus_inputs"] == raw["optimizer_updates"] == 0
    fit_eps = {row["episode"] for g in plan["groups"].values() for row in g["episodes"] if row["role"] == "fit"}
    all_train = {row["episode"] for g in plan["groups"].values() for row in g["episodes"]}
    assert set(fit["basis_episodes"]) == fit_eps and len(fit_eps) == 234
    assert set(fit["coverage"]["episodes"]) == all_train and len(all_train) == 308
    assert fit["coverage"]["unique_windows"] == 1232
    rows = raw["rows"]
    assert [row["index"] for row in rows] == plan["validation"]
    by_episode = defaultdict(list)
    for row in rows:
        by_episode[row["episode"]].append(row)
    assert len(by_episode) == 71 and not (all_train & by_episode.keys())
    errors = {k:np.mean([np.mean([r["errors"][k] for r in rs], axis=0) for rs in by_episode.values()], axis=0) for k in ARMS}
    ratios = {k:(v/errors["native"]).tolist() for k,v in errors.items()}
    qualified = max(ratios["pose_and_detail"]) <= plan["clean_limit"]
    result = dict(utc=now(), job=job, plan=plan["identity_sha256"], frozen=True, episodes=71, windows=len(rows),
                  source_sha256=sha(source), fit=fit["path"], fit_sha256=fit["sha256"], fit_bytes=fit["bytes"],
                  clean_action_ratios=ratios, clean_action_error={k:v.tolist() for k,v in errors.items()},
                  qualified=qualified, changed_from_pose=sum(r["changed_from_pose"] for r in rows),
                  active_windows=sum(r["support"]["active_tiles"]>0 for r in rows), optimizer_updates=0, plus_inputs=0)
    write(BASE / "verified.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "run", "audit"))
    cli.add_argument("args", nargs="*")
    args = cli.parse_args()
    {"freeze":freeze, "run":run, "audit":audit}[args.mode](*args.args)
