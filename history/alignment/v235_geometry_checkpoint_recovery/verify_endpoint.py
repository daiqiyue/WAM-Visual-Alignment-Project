"""Independently inspect the actual terminal optimizer, RNG, and clean validation."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import torch

from v33.common import now, sha, write
from v92_checkpoint_io.checkpoint import decompress, stream_sha
from v166_clean_object_motion_readout.probe import slurm_done
from v229_wrist_depth_policy import verify_midpoint
from v235_geometry_checkpoint_recovery import entry


def terminal_payload(completed, converted):
    point = completed["point"]
    receipt = point["receipt"]
    path = Path(receipt["path"])
    assert path.stat().st_size == receipt["bytes"] and sha(path) == receipt["sha256"]
    with path.open("rb") as source:
        content = decompress(source)
    assert content.getbuffer().nbytes == receipt["uncompressed_bytes"]
    assert stream_sha(content) == receipt["uncompressed_sha256"]
    state = torch.load(content, map_location="cpu", weights_only=False)
    assert state["step"] == point["step"] == 15000 and state["exact_training_resume_available"]
    assert state["plan_sha256"] == converted["identity_sha256"] and state["sources"] == converted["sources"]
    assert state["coverage"] == completed["coverage"] and completed["coverage"]["unique_episodes"] == 308
    parameters = state["parameters"]
    optimizer = state["optimizer"]
    groups = optimizer["param_groups"]
    names = state["optimizer_parameter_names"]
    assert len(groups) == len(names)
    ordered = list(zip((n for g in names for n in g), (p for g in groups for p in g["params"]), strict=True))
    assert len(ordered) == len(parameters) == len(optimizer["state"]) == 336
    assert {key for key,_ in ordered} == set(parameters) and {index for _,index in ordered} == set(optimizer["state"])
    for name, ident in ordered:
        weight = parameters[name]
        slots = optimizer["state"][ident]
        assert weight.dtype == torch.float32 and torch.isfinite(weight).all()
        assert float(slots["step"]) == 15000
        for key in ("exp_avg", "exp_avg_sq"):
            item = slots[key]
            assert item.dtype == torch.float32 and item.shape == weight.shape and torch.isfinite(item).all()
    assert state["rng"]["torch"].numel() and state["rng"]["cuda"]
    return dict(path=str(path), sha256=receipt["sha256"], parameters=len(parameters),
                optimizer_slots=len(optimizer["state"]), every_optimizer_count=15000, cuda_rng=True)


def run(branch):
    info, original, converted = entry.checked(branch)
    launch = entry.launch_record(branch)
    job = launch["training_job"]
    slurm_done(job)
    base = entry.model(branch).OUT
    root = base / f"GPU_{job}"
    final = root / "completed.json"
    completed = entry.read(final)
    assert completed["job"] == job and completed["plan"] == original["identity_sha256"]
    assert completed["original_clean_only"] and completed["new_updates"] == 5000 and completed["point"]["full_restore_exact"]
    assert sha(root / "updates.jsonl") == completed["updates_sha256"]
    assert sha(completed["point"]["validation"]) == completed["point"]["validation_sha256"]
    assert len((root/"updates.jsonl").read_text().splitlines()) == 5000
    payload = terminal_payload(completed, converted)
    with patch.object(verify_midpoint, "MIDPOINT", 15000):
        assert verify_midpoint.verify(branch, job, validation_only=True)
    validation = base / f"verified_clean_15000_matched_validation_only_{job}.json"
    measurements = entry.read(validation)
    assert measurements["job"] == job and measurements["new_updates"] == 5000
    assert measurements["auxiliary_updates"] == 1250
    result = dict(utc=now(), status="verified_endpoint", branch=branch, job=job, new_updates=5000,
                  auxiliary_updates=1250, original_clean_only=True, native_start_equal=True,
                  windows=completed["coverage"]["unique_windows"], gpu_full_restore_exact=True,
                  checkpoint=payload, metrics=measurements["metrics"], scored_rollouts=0,
                  sources={str(p): sha(p) for p in (final, validation, Path(__file__))})
    out = entry.BASE / f"verified_terminal_{branch}_{job}.json"
    assert not out.exists()
    write(out, result)
    print(out, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("branch", choices=entry.BRANCHES)
    run(parser.parse_args().branch)
