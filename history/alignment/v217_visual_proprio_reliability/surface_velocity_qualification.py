"""Verify a clean surface consistency loss on the actual frozen policy and video LoRA."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import os

import numpy as np
import torch

from v33.common import digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v166_clean_object_motion_readout.probe import read
from v218_proprio_memory_projection import screen as contract

from . import probe, static_context_screen as original, static_work_surface_screen as work
from .surface_velocity import decoder_velocity, surface_consistency


BASE = original.BASE / "velocity_qualification"
PLAN = BASE / "plan.json"


def cpu_test():
    from v6.readout import MultiLayerActionHead
    from v104_action_key_runtime.test_cpu import tiny_native

    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(22028)
        head = MultiLayerActionHead(tiny_native(), bridge=torch.nn.Identity())
        agent = SimpleNamespace(model=SimpleNamespace(action_model=head))
        item = dict(actions=np.random.default_rng(12).normal(size=(8, 8)).astype(np.float32),
                    action_mask=np.ones((8, 8), dtype=np.float32), state=np.zeros((1, 16), dtype=np.float32))
        agent.action_loss = lambda mem, window: head(mem, torch.from_numpy(window["actions"])[None],
            torch.from_numpy(window["action_mask"])[None], torch.from_numpy(window["state"])[None], repeats=4)
        memories = [torch.randn(1, 784, 32, requires_grad=True) for _ in range(8)]
        mask = torch.arange(784).ge(14) & torch.arange(784).lt(38)
        rng = torch.get_rng_state()
        loss, _, target = surface_consistency(agent, memories, item, 510, mask)
        grad, *others = torch.autograd.grad(loss, memories, allow_unused=True)
        assert loss.detach().item() > 0 and not target.requires_grad
        assert grad[:, mask].any() and not grad[:, ~mask].any() and all(g is None for g in others)
        assert torch.equal(rng, torch.get_rng_state())
        _, repeat, _ = decoder_velocity(agent, memories, item, 510)
        assert torch.equal(target, repeat) and head._memories is None
        return dict(loss=float(loss.detach()), gradient_norm=float(grad.norm()), unmasked_gradient=0.,
                    native_16_block_reduced_width=True, identical_noising_and_global_rng=True)


def admitted_labels():
    with patch.object(original, "matched_masks", work.work_surface_masks):
        _plan, records, _coverage, sources, _rejected = original.label_readback()
    return records, sources


def freeze():
    assert not PLAN.exists()
    screen = read(work.BASE / "screen_submission.json")
    assert observe(screen["job"]) == ("COMPLETED", "0:0")
    comparison = work.BASE / "independent_readback.json"
    result = read(comparison)
    assert result["job"] == screen["job"] and result["metrics"]["train"]["episodes"] == 8
    records, sources = admitted_labels()
    assert all(sha(path) == value for path, value in sources.items())
    per_episode = defaultdict(list)
    for key, (row, _mask) in records.items():
        if row["split"] == "train":
            per_episode[row["episode"]].append(key)
    keys = [list(min(values, key=lambda key: digest([22028, key]))) for values in per_episode.values()]
    assert len(keys) == 8
    paths = [Path(__file__), Path(surface_consistency.__code__.co_filename), Path(original.__file__), Path(work.__file__),
             BASE / "QUALIFY_GPU.sbatch", comparison, original.PLAN, probe.PLAN]
    plan = dict(utc=now(), tests=cpu_test(), keys=keys, label_receipts=sources, original_clean_only=True,
                sources={str(path): sha(path) for path in paths}, policy_updates=0, scratch_only=True)
    plan["identity_sha256"] = digest(plan)
    write(PLAN, plan)
    print(PLAN, keys, flush=True)


def group_norm(grads):
    return sum(float(g.float().square().sum()) for g in grads if g is not None)**.5


def run():
    from v6.data import Windows
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load
    from v124_future_noise_medoid import screen as load_native

    device = contract.allocation(torch)
    assert "H100" in device["model"]
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    settings = read(PLAN)
    identity = settings["identity_sha256"]
    assert identity == digest({key: val for key, val in settings.items() if key != "identity_sha256"})
    assert settings["original_clean_only"] and all(sha(p) == s for p, s in settings["sources"].items())
    records, sources = admitted_labels()
    assert sources == settings["label_receipts"]
    job = os.environ["SLURM_JOB_ID"]
    out = BASE / f"GPU_{job}"
    out.mkdir()
    agent = load_native.restore(out / "runtime", load_native.checked())
    parent = probe.checked()
    checkpoint = parent["checkpoint"]
    assert load(checkpoint["receipt"], agent, read(parent["anchor_plan"]))["step"] == 10000
    assert sha(checkpoint["receipt"]["path"]) == checkpoint["receipt"]["sha256"]
    start = fingerprint(agent.model)
    assert start == checkpoint["fingerprint"] and agent.teacher is None
    video = [p for p in agent.e.transformer.parameters() if p.requires_grad]
    assert video
    dataset = Windows("train")
    rows = []
    for i, key in enumerate(settings["keys"]):
        row, (selected, _) = records[tuple(key)]
        assert row["split"] == "train"
        item = dataset.at(dict(episode_index=row["episode"], frame=row["frame"], task_index=row["task"], split="train"))
        mask = torch.as_tensor(selected, dtype=torch.bool, device="cuda")
        agent.train_mode()
        hidden, metadata = agent.action_conditioning_pass(item["current"], 220300 + i)
        assert not metadata["GT_future_in_condition"] and metadata["camera_order"] == ["external", "wrist"]
        memories = agent.memories(hidden, item["current"])
        standard, raw, _ = decoder_velocity(agent, memories, item, 510220 + i)
        std = group_norm(torch.autograd.grad(standard, video, allow_unused=True, retain_graph=True))
        aux, shadow, target = surface_consistency(agent, memories, item, 510220 + i, mask)
        assert torch.equal(raw.detach(), target) and not target.requires_grad
        first, *remaining = torch.autograd.grad(aux, [memories[0], *memories[1:], *video], allow_unused=True)
        assert not first[:, ~mask].any() and all(g is None for g in remaining[:7])
        aux_norm = group_norm(remaining[7:])
        measurements = [float(standard.detach()), float(aux.detach()), std, aux_norm]
        assert np.isfinite(measurements).all()
        rows.append(dict(row, cells=int(mask.sum()), native_fm=measurements[0], auxiliary=measurements[1],
                         native_to_video_lora=std, auxiliary_to_video_lora=aux_norm,
                         actual_velocity_changed=not torch.equal(shadow.detach(), target),
                         unselected_direct_gradient=0.))
        print("SURFACE_GRADIENT", row["episode"], row["view"], measurements, flush=True)
    assert fingerprint(agent.model) == start and agent.teacher is None
    write(out / "completed.json", dict(plan=identity, job=job, device=device, rows=rows, policy_updates=0,
                                      new_rollouts=0, shared_writes=0))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    freeze() if parser.parse_args().freeze else run()
