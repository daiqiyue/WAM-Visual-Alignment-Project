"""Read live action-facing wrist patches and verify the object-only supervision gradient."""

from pathlib import Path
import os

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v227_clean_metric_geometry import depth
from . import prepare, readout


BASE = prepare.BASE


def extract(runtime, projection, plan, rigs, split, out):
    import torch
    from v6.data import Windows
    from v157_clean_carried_regions.probe import assert_reader
    from v204_local_foreground_alignment.data import DIM, SHIFT
    from v228_action_metric_depth.qualify import features

    dataset = Windows(split)
    rows = {k: [] for k in ("targets", "rays", "offset", "geometry", "visual", "shifted", "episodes", "task", "tiles")}
    with torch.no_grad():
        for idx, sample in enumerate(plan["rows"][split]):
            w = sample["window"]
            item = dataset.at(w)
            assert item["split"] == split
            obs = item["current"]
            seed = 176000 + w["episode_index"] * 10000 + w["frame"]
            hidden, meta = runtime.action_conditioning_pass(obs, seed)
            assert not meta["GT_future_in_condition"] and meta["camera_order"] == ["external", "wrist"]
            memory = runtime.memories(hidden, obs)[0]
            if idx == 0:
                assert_reader(runtime, item, seed, memory)
            wrist = features(memory, projection)[1]
            rolled = wrist.reshape(14, 14, DIM).roll(SHIFT, dims=(0, 1)).reshape_as(wrist)
            points = sample["tiles"]
            tiles = [p["tile"] for p in points]
            rays = np.asarray([p["ray"] for p in points])
            offset, _ = prepare.grip_rays(rigs[obs.instruction]["geometry"]["wrist"])
            fields = dict(targets=[p["target"] for p in points], rays=rays, offset=np.broadcast_to(offset, rays.shape),
                          geometry=readout.geometry(w["task_index"], tiles, rays, obs.proprio),
                          visual=wrist[tiles].cpu().numpy(), shifted=rolled[tiles].cpu().numpy(),
                          episodes=[w["episode_index"]] * len(tiles), task=[w["task_index"]] * len(tiles), tiles=tiles)
            for k,v in fields.items():
                rows[k].extend(v)
            if (idx + 1) % 100 == 0:
                print("GRIP_SURFACE_WINDOWS", split, idx + 1, flush=True)
    data = {k: np.asarray(v) for k,v in rows.items()}
    assert len(data["tiles"]) == plan["coverage"][split]["tiles"]
    np.savez_compressed(out / f"{split}.npz", **data)
    return data


def gradients(runtime, projection, plan, rigs, weights):
    import torch
    from v6.data import Windows
    from v159_carried_region_alignment.qualify import actor
    from v228_action_metric_depth.qualify import features, gradient_metrics, permitted_support

    dataset = Windows("train")
    output = []
    params = [p for p in runtime.e.transformer.parameters() if p.requires_grad]
    for task in plan["coverage"]["train"]["tasks"]:
        rows = [r for r in plan["rows"]["train"] if r["window"]["task_index"] == task]
        sample = min(rows, key=lambda r: digest([237, "gradient", r["window"]]))
        w, points = (sample[k] for k in ("window", "tiles"))
        data = dataset.at(w)
        obs = data["current"]
        index = 76000 + w["episode_index"] * 10000 + w["frame"]
        tiles = [p["tile"] for p in points]
        rays = np.asarray([p["ray"] for p in points])
        geom = readout.geometry(task, tiles, rays, obs.proprio)
        origin, _ = prepare.grip_rays(rigs[obs.instruction]["geometry"]["wrist"])
        runtime.train_mode()
        act_loss, memory = actor(runtime, data, index)
        visual = features(memory, projection)[1, tiles]
        tensor = lambda x: torch.as_tensor(x, device=memory.device, dtype=torch.float32)
        baseline = tensor(geom @ weights[:geom.shape[1]])
        corrected = baseline + visual @ tensor(weights[geom.shape[1]:])
        prediction = tensor(origin) + corrected[:, None] * tensor(rays)
        target = tensor([p["target"] for p in points])
        penalty = torch.nn.functional.smooth_l1_loss(prediction, target, beta=.015)
        original = torch.autograd.grad(act_loss, params, allow_unused=True, retain_graph=True)
        direct, *auxiliary = torch.autograd.grad(penalty, [memory, *params], allow_unused=True)
        support = permitted_support(direct, 1, torch.tensor(tiles, device=memory.device))
        result = dict(window=w, selected_tiles=tiles, direct_wrist_tiles=support,
                      model_gradient=gradient_metrics(original, auxiliary), loss=float(penalty.detach()))
        output.append(result)
        print("GRIP_OBJECT_GRADIENT", result, flush=True)
    return output


def run():
    import torch
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen
    from v166_clean_object_motion_readout.probe import slurm_done
    from v204_local_foreground_alignment.data import DIM, SEED
    from v217_visual_proprio_reliability import probe as anchor

    source = depth.read(BASE / "submission.json")
    slurm_done(source["prepare"])
    plan = depth.read(prepare.PLAN)
    submitted = depth.read(BASE / "readout_submission.json")
    assert submitted["label_plan"] == plan["identity_sha256"] and submitted["job"] == os.environ["SLURM_JOB_ID"]
    assert all(sha(path) == expect for path, expect in submitted["sources"].items())
    assert plan["identity_sha256"] == digest({k: v for k,v in plan.items() if k != "identity_sha256"})
    assert plan["original_clean_only"] and all(sha(p) == h for p,h in plan["source_sha256"].items())
    assert plan["coverage"]["validation"]["episodes"] >= 20
    readout.self_test()
    device = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    job = os.environ["SLURM_JOB_ID"]
    out = BASE / f"GPU_{job}"
    out.mkdir()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    runtime = screen.restore(out / "runtime", screen.checked())
    parent = anchor.checked()
    point = parent["checkpoint"]
    assert point["receipt"]["sha256"] == plan["point"]
    assert load(point["receipt"], runtime, depth.read(parent["anchor_plan"]))["step"] == 10000
    assert fingerprint(runtime.model) == point["fingerprint"] and runtime.teacher is None
    projection = torch.randn((2048, DIM), generator=torch.Generator().manual_seed(SEED)).cuda() / DIM**.5
    rigs = depth.read(prepare.camera.CALIBRATION)["camera_calibration"]
    train = extract(runtime, projection, plan, rigs, "train", out)
    coefficients = readout.fit(train)
    held = extract(runtime, projection, plan, rigs, "validation", out)
    assert not set(train["episodes"]) & set(held["episodes"])
    scores = readout.score(held, coefficients)
    evidence = gradients(runtime, projection, plan, rigs, coefficients["visual"])
    assert fingerprint(runtime.model) == point["fingerprint"]
    write(out / "completed.json", dict(utc=now(), job=job, device=device["NodeList"], plan=plan["identity_sha256"],
          original_clean_only=True, no_oracle_policy_input=True, new_updates=0, new_rollouts=0, shared_writes=0,
          weights_unchanged=True, readout=coefficients["visual"].tolist(), metrics=scores, gradients=evidence,
          hashes={split: sha(out / f"{split}.npz") for split in prepare.SPLITS}))
    print("GRIP_RELATIVE_READOUT", scores["all"], scores["near_gripper"], flush=True)


if __name__ == "__main__":
    run()
