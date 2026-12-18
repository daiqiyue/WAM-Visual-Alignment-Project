"""Measure the contribution of static-surface value variation in native clean actions."""

from collections import Counter
from contextlib import contextmanager
import os
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v166_clean_object_motion_readout.probe import read

from .static_context_labels import BASE, PLAN


PURE = .98
LIMIT = 32
VIEWS = ("image", "wrist_image")
ARMS = ("room_replace", "work_surface_replace")


def matched_masks(field, view, seed):
    assert field.shape == (2, 196) and view in VIEWS
    pools = [np.flatnonzero(row >= PURE * 65535) for row in field]
    count = min(len(pools[0]), len(pools[1]), LIMIT)
    if count < 2:
        return None
    order = np.random.default_rng(seed)
    masks = []
    for pool in pools:
        mask = np.zeros((2, 14, 2, 14), dtype=bool)
        pixel = order.choice(pool, count, replace=False)
        mask[0, pixel // 14, VIEWS.index(view), pixel % 14] = True
        masks.append(mask.reshape(784))
    assert not (masks[0] & masks[1]).any()
    return masks


def values_to_mean(values, mask):
    import torch

    assert values.ndim == 3 and values.shape[1] == mask.numel() == 784
    mean = values[:, mask].float().mean(dim=1, keepdim=True).to(values.dtype)
    return torch.where(mask[None, :, None], mean, values)


@contextmanager
def replace_values(agent, mask):
    native = agent.model.action_model.native
    layer = native.model.transformer_blocks[0].attn1
    assert layer.processor.__class__.__name__ == "AttnProcessor2_0" and not layer.norm_cross
    calls = []

    def edit(_module, _inputs, values):
        out = values_to_mean(values, mask)
        calls.append(int((out != values).sum()))
        return out

    handle = layer.to_v.register_forward_hook(edit)
    try:
        yield calls
    finally:
        handle.remove()


def label_readback():
    plan = read(PLAN)
    dispatch = read(BASE / "submission.json")
    assert dispatch["plan"] == plan["identity_sha256"] and dispatch["shared_writes"] == 0
    assert plan["identity_sha256"] == digest({key: val for key, val in plan.items() if key != "identity_sha256"})
    assert all(sha(path) == value for path, value in plan["sources"].items())
    available, sources = {}, {}
    coverage = Counter()
    rejected = []
    for shard in range(2):
        assert observe(f"{dispatch['array']}_{shard}") == ("COMPLETED", "0:0")
        path, = BASE.glob(f"GPU_*_s{shard}/completed.json")
        report = read(path)
        assert report["plan"] == plan["identity_sha256"] and report["shard"] == shard
        assert report["synthetic_rgb_saved"] == report["new_rollouts"] == report["policy_updates"] == report["shared_writes"] == 0
        assert sha(report["grid"]) == report["grid_sha256"]
        sources[str(path)] = sha(path)
        expected = {(case["replay"]["episode"], int(frame), view):
                    (task["task"], case["replay"]["split"])
                    for task in plan["tasks"][shard::2] for case in task["cases"]
                    for frame, views in case["frames"].items() for view in views}
        with np.load(report["grid"], allow_pickle=False) as file:
            fields = file["grid"]
        assert fields.shape == (len(report["rows"]), 2, 196) and fields.dtype == np.uint16
        assert (fields.astype(np.int32).sum(axis=1) <= 65536).all()
        current = set()
        for row, field in zip(report["rows"], fields, strict=True):
            key = row["episode"], row["frame"], row["view"]
            assert expected[key] == (row["task"], row["split"]) and key not in current
            current.add(key)
            masks = matched_masks(field, row["view"], row["episode"] * 4096 + row["frame"])
            coverage[row["split"] + "_" + row["view"] + "_labeled"] += 1
            if masks is not None:
                assert key not in available
                coverage[row["split"] + "_" + row["view"] + "_eligible"] += 1
                available[key] = row, masks
        rejected.extend(report["rejected"])
    return plan, available, dict(coverage), sources, rejected


def run():
    import torch
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen as load_native
    from v218_proprio_memory_projection.screen import action_pair, allocation, losses

    from . import probe

    device = allocation(torch)
    lock = read(BASE / "screen_plan.json")
    identity = lock["identity_sha256"]
    assert identity == digest({key: val for key, val in lock.items() if key != "identity_sha256"})
    assert (lock["pure_fraction"], lock["max_cells"], lock["arms"]) == (PURE, LIMIT, list(ARMS))
    assert all(sha(path) == value for path, value in lock["sources"].items())
    plan, cases, coverage, sources, rejected = label_readback()
    assert lock["label_plan"] == plan["identity_sha256"]
    out = BASE / f"SCREEN_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    evidence = dict(utc=now(), device=device, sources=sources, plan=plan["identity_sha256"], screen_plan=identity, coverage=coverage,
                    rejected_labels=rejected, training_updates=0, new_rollouts=0, shared_writes=0)
    if not cases:
        write(out / "completed.json", dict(evidence, status="no_count_matched_surface_views"))
        return
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    parent = probe.checked()
    checkpoint = parent["checkpoint"]
    runtime = load_native.restore(out / "runtime", load_native.checked())
    assert load(checkpoint["receipt"], runtime, read(parent["anchor_plan"]))["step"] == 10000
    assert fingerprint(runtime.model) == checkpoint["fingerprint"] and runtime.teacher is None
    runtime.model.eval()
    datasets = {split: Windows(split) for split in ("train", "validation")}
    rows = []
    with torch.no_grad():
        for (episode, frame, view), (record, masks) in sorted(cases.items()):
            split = record["split"]
            seed = 221_000 + 4096 * episode + frame
            item = datasets[split].at(dict(episode_index=episode, frame=frame, task_index=record["task"], split=split))
            hidden, metadata = runtime.action_conditioning_pass(item["current"], seed)
            assert not metadata["GT_future_in_condition"] and metadata["camera_order"] == ["external", "wrist"]
            memories = runtime.memories(hidden, item["current"])
            cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
            nominal = action_pair(runtime, item, seed, memories)
            scores = {"native": losses(runtime, nominal, item)}
            altered = {}
            for arm, mask in zip(ARMS, masks, strict=True):
                mask = torch.as_tensor(mask, device="cuda")
                with replace_values(runtime, mask) as substitutions:
                    commands = action_pair(runtime, item, seed, memories)
                assert len(substitutions) == 4
                scores[arm] = losses(runtime, commands, item)
                altered[arm] = dict(changed_projection_elements=substitutions,
                                    first_four_XYZ_RMS=float(np.sqrt(np.square(commands[:4, :3]-nominal[:4, :3]).mean())),
                                    gripper_steps_changed=int((commands[:, 6] != nominal[:, 6]).sum()))
            assert np.array_equal(action_pair(runtime, item, seed, memories), nominal)
            assert torch.equal(cpu_rng, torch.get_rng_state()) and torch.equal(gpu_rng, torch.cuda.get_rng_state())
            rows.append(dict(record, cells=int(masks[0].sum()), normalized_continuous_MAE=scores, interventions=altered))
            if len(rows) % 20 == 0:
                print("STATIC_CONTEXT_ACTION", len(rows), flush=True)
    assert fingerprint(runtime.model) == checkpoint["fingerprint"] and runtime.teacher is None
    write(out / "completed.json", dict(evidence, rows=rows, checkpoint=checkpoint["receipt"]["sha256"],
                                      status="completed_mechanistic_screen"))
    print(out, coverage, len(rows), flush=True)


if __name__ == "__main__":
    run()
