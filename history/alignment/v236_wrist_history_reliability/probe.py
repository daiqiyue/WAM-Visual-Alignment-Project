"""Measure how native wrist history transmits observation and latent uncertainty."""

from argparse import ArgumentParser
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import digest, now, sha, write
from v234_wrist_history_screen import probe as history


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
ARMS = ("native", "same_index", "transported")
CHANGES = ("observed_current", "observed_past", "observed_both", "future_latent")
OFFSET = 1_000_003
MOTION_THRESHOLD_M = .02


def factor(observed, future):
    return dict(observed, z=future["z"])


def displacement(original, changed, valid):
    gap = (original - changed)[:, :6]
    assert gap.shape == valid.shape == (8, 6)
    return [float(np.sqrt(np.square(gap[part][valid[part]]).mean())) for part in (slice(None), slice(4))]


def preflight():
    history.tests()
    first = dict(cond=np.array([3, 4]), z=np.array([7, 8]), mask=np.array([1, 0]))
    second = dict(cond=np.array([10, 12]), z=np.array([14, 16]))
    mixed = factor(second, first)
    assert mixed["cond"] is second["cond"] and mixed["z"] is first["z"]
    assert np.array_equal(mixed["cond"] * first["mask"] + mixed["z"] * (1 - first["mask"]), [10, 8])
    valid = np.ones((8, 6), dtype=bool)
    before = np.zeros((8, 7))
    moved = before.copy()
    moved[4:, :6] = 2
    moved[:, 6] = 1
    full, first_four = displacement(before, moved, valid)
    assert full == np.sqrt(2) and first_four == 0


def freeze():
    from v166_clean_object_motion_readout.probe import slurm_done

    assert not PLAN.exists() and not os.environ.get("CUDA_VISIBLE_DEVICES")
    preflight()
    result_file = history.BASE / "verified.json"
    proof = history.read(result_file)
    slurm_done(proof["job"])
    source = history.BASE / f"GPU_{proof['job']}" / "completed.json"
    old = history.read(source)
    original = history.read(history.PLAN)
    assert proof["source_sha256"][str(source)] == sha(source)
    assert old["plan"] == original["identity_sha256"] and old["original_clean_only"]
    assert old["new_policy_updates"] == old["scored_rollouts"] == 0
    assert len(old["rows"]) == len(original["fixed_action_validation"]) == 142
    sources = [Path(__file__), BASE / "PROBE_GPU.sbatch", source, result_file,
               history.PLAN, Path(history.__file__), *map(Path, original["native_source_sha256"])]
    plan = dict(utc=now(), fixed_action_validation=original["fixed_action_validation"],
                checkpoint=original["native_checkpoint"], v234_action_replay=str(source),
                offset=OFFSET, threshold_m=MOTION_THRESHOLD_M, action_seed_formula="168000+index+1",
                previous_gap_frames=history.AGE, original_clean_only=True, will_train=False,
                changes=list(CHANGES), arms=list(ARMS), sources={str(p): sha(p) for p in sources})
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print("WRIST_HISTORY_RELIABILITY_FROZEN", plan["identity_sha256"], flush=True)


def memory_draws(runtime, observation, seed, *, future):
    import torch

    base = runtime.prepare_current(observation, seed, 1)
    alt = runtime.prepare_current(observation, seed + OFFSET, 1)
    for key in ("mask", "indicator", "prompt"):
        assert torch.equal(base[key], alt[key])
    assert torch.equal(base["scheduler"].sigmas, alt["scheduler"].sigmas)
    mask = base["mask"].bool().expand_as(base["cond"])
    assert mask.any() and (~mask).any()
    assert not torch.equal(base["cond"][mask], alt["cond"][mask])
    assert not torch.equal(base["z"][~mask], alt["z"][~mask])
    scopes = {"base": base, "observed": factor(alt, base)}
    if future:
        scopes["latent"] = factor(base, alt)
    memory = {}
    for key, prepared in scopes.items():
        with patch.object(runtime, "prepare_current", return_value=prepared) as called:
            output, meta = runtime.action_conditioning_pass(observation, seed)
        called.assert_called_once_with(observation, seed, 1)
        assert not meta["GT_future_in_condition"] and meta["camera_order"] == ["external", "wrist"]
        memory[key] = runtime.memories(output, observation)
    return memory


def run():
    import torch
    from v6.checkpoint import rng
    from v6.data import Windows
    from v34.verify_training import same_values
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen as native
    from v124_future_noise_medoid.consensus import normalized_actions
    from v217_visual_proprio_reliability import probe as anchor
    from v218_proprio_memory_projection.screen import action_pair, allocation, losses
    from v224_pose_surface_prior.policy import prior_from_receipt

    plan = history.read(PLAN)
    assert plan["identity_sha256"] == digest({k: v for k, v in plan.items() if k != "identity_sha256"})
    assert all(sha(p) == h for p, h in plan["sources"].items())
    assert plan["offset"] == OFFSET and plan["threshold_m"] == MOTION_THRESHOLD_M
    device = allocation(torch)
    assert "H100" in device["model"]
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    job = os.environ["SLURM_JOB_ID"]
    out = BASE / f"GPU_{job}"
    out.mkdir()
    runtime = native.restore(out / "runtime", native.checked())
    parent = anchor.checked()
    point = parent["checkpoint"]
    assert point["receipt"]["sha256"] == plan["checkpoint"]
    assert load(point["receipt"], runtime, history.read(parent["anchor_plan"]))["step"] == 10000
    assert fingerprint(runtime.model) == point["fingerprint"] and runtime.teacher is None
    runtime.model.eval()
    held = Windows("validation")
    prior, _ = prior_from_receipt()
    rigs = history.read(history.camera.CALIBRATION)["camera_calibration"]
    planes = history.read(history.physical.BASE / "verified.json")["training_plane_medians"]
    refs = history.read(plan["v234_action_replay"])["rows"]
    rows = []
    with torch.no_grad():
        for index, ref in zip(plan["fixed_action_validation"], refs, strict=True):
            w = held.spec(index)
            item = held.at(w)
            current = item["current"]
            seed = 168000 + index
            random_before = rng()
            present = memory_draws(runtime, current, seed, future=True)
            if ref["cells"]:
                assert w["frame"] >= history.AGE
                past_item = held.at(dict(w, frame=w["frame"] - history.AGE))
                previous = past_item["current"]
                assert previous.instruction == current.instruction
                rig = rigs[current.instruction]["geometry"]["wrist"]
                dst, src = history.indices(previous, current, prior, rig, planes[str(w["task_index"])]["world_z"])
                assert len(dst) == ref["cells"] and int(np.count_nonzero(src != dst)) == ref["moved_cells"]
                previous_draws = memory_draws(runtime, previous, seed - 1, future=False)
                motion = float(np.linalg.norm(np.asarray(current.proprio[:3]) - np.asarray(previous.proprio[:3])))
            else:
                dst = src = None
                motion = None

            def act(memory):
                return action_pair(runtime, item, seed, memory)

            controls = {key: act(reading) for key, reading in present.items()}
            result = {}
            valid = item["action_mask"][:, :6].astype(bool)
            for method in ARMS:
                if method == "native" or dst is None:
                    initial = controls["base"]
                    changes = (controls["observed"], initial, controls["observed"], controls["latent"])
                else:
                    old_tiles = dst if method == "same_index" else src

                    def mixed(c, p):
                        return act(history.blended(present[c], previous_draws[p][0], dst, old_tiles))

                    initial = mixed("base", "base")
                    changes = (mixed("observed", "base"), mixed("base", "observed"),
                               mixed("observed", "observed"), mixed("latent", "base"))
                error = losses(runtime, initial, item)
                assert error == ref["scores"][method], (item["key"], method, error, ref["scores"][method])
                base_action = normalized_actions(initial, runtime.adapter.stats)
                response = {}
                for name, control in zip(CHANGES, changes, strict=True):
                    after = normalized_actions(control, runtime.adapter.stats)
                    response[name] = dict(distance=displacement(base_action, after, valid), error=losses(runtime, control, item))
                result[method] = dict(canonical_error=error, **response)
            assert np.array_equal(act(present["base"]), controls["base"])
            assert same_values(random_before, rng())
            rows.append(dict(key=item["key"], episode=w["episode_index"], task=w["task_index"],
                             motion_metres=motion, tiles=ref["cells"], scopes=result))
            if len(rows) % 30 == 0:
                print("WRIST_HISTORY_MEASURED", len(rows), flush=True)
    assert len(rows) == 142 and fingerprint(runtime.model) == point["fingerprint"]
    write(out / "completed.json", dict(utc=now(), job=job, plan=plan["identity_sha256"], model=device,
           original_clean_only=True, no_future_rgb=True, updates=0, rollouts=0, shared_writes=0, rows=rows))
    print("WRIST_HISTORY_MEASURED", len(rows), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    {"freeze": freeze, "run": run}[parser.parse_args().stage]()
