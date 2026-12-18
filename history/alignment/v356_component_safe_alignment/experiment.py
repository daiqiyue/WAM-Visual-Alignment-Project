"""Qualify the component-constrained update on the exact matched smoke sequence."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v216_contact_direct.live_readback import json_lines
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import train
from v344_action_safe_spatial import experiment as aggregate
from v355_action_component_gradient import probe

from . import constraints, train_step


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
AXIS_MATERIAL_COSINE = -.02
REQUIRED_WINDOWS = 8
DECOMPOSITION_MAX_ERROR = .05


def prepare():
    train.assert_training_allowed()
    old = read(aggregate.PLAN)
    assert old["identity_sha256"] == digest({k: v for k, v in old.items() if k != "identity_sha256"})
    assert all(sha(f) == h for f, h in old["sources"].items())
    evidence_path = probe.BASE / "verified.json"
    evidence = read(evidence_path)
    p = probe.checked()
    assert evidence["no_training_or_new_rollouts"] and evidence["plan"] == p["identity_sha256"]
    source = probe.BASE / f"GPU_{evidence['gpu_job']}/completed.json"
    assert evidence["source_sha256"] == sha(source)
    reports = read(source)["results"]
    counts = {}
    for label in probe.COMPONENTS[1:3]:
        counts[label] = {}
        for step, report in reports.items():
            rows = report["rows"]
            assert len(rows) == 30 and all(r["action_horizon"] == 8 for r in rows)
            assert max(r["relative_bf16_decomposition_error"] for r in rows) <= DECOMPOSITION_MAX_ERROR
            scores = [r["cosines"][label]["after"] for r in rows]
            counts[label][step] = sum(s is not None and s < AXIS_MATERIAL_COSINE for s in scores)
    passed = [label for label, steps in counts.items() if min(steps.values()) >= REQUIRED_WINDOWS]
    print("MATERIAL_RESIDUAL_CONFLICT_COUNTS", counts, "eligible", passed, flush=True)
    assert passed, "No component consistently opposed after aggregate projection on the locked clean windows"
    files = [Path(__file__), Path(constraints.__file__), Path(train_step.__file__), Path(probe.__file__),
             *(BASE / name for name in ("GPU.sbatch", "CPU.sbatch")), aggregate.PLAN, evidence_path, source]
    record = {k: v for k, v in old.items() if k not in ("identity_sha256", "utc", "sources", "intervention")}
    record.update(utc=now(), intervention="Project only the spatial video-LoRA gradient into four "
                  "nonnegative half-spaces, then use the existing quarter cap",
                  matched_aggregate_plan=old["identity_sha256"],
                  diagnostic_criterion=dict(max_reconstruction_error=DECOMPOSITION_MAX_ERROR,
                      cosine_below=AXIS_MATERIAL_COSINE, windows_per_checkpoint=REQUIRED_WINDOWS,
                      counts=counts, eligible_components=passed),
                  sources={**old["sources"], **{str(f): sha(f) for f in files}})
    record["identity_sha256"] = digest(record)
    assert not PLAN.exists()
    write(PLAN, record)


def smoke():
    with patch.multiple(train, BASE=BASE, PLAN=PLAN, step=train_step.step):
        train.run("smoke")


def audit(job):
    slurm_done(job)
    with patch.object(train, "PLAN", PLAN):
        p = train.checked()
    out = BASE / f"GPU_{job}_smoke"
    runtime_proof, trace = out / "completed.json", out / "updates.jsonl"
    done = read(runtime_proof)
    assert done["plan"] == p["identity_sha256"] and done["actual_updates"] == 16
    assert done["only_original_clean"] and done["no_teacher_in_policy"] and done["restore_exact"]
    assert done["trace_sha256"] == sha(trace)
    rows = json_lines(trace)
    for row, spec in zip(rows, p["schedule"][:16], strict=True):
        assert (row["step"], row["key"]) == (spec["index"] + 1, spec["key"])
    assert all(row["component_projection"] is None for row in rows[:3])
    assert rows[3]["gradient"]["future_direct_zero"] and rows[3]["gradient"]["video_lora"] > 0
    applied = 0
    for row in rows[3:]:
        m = row["component_projection"]
        assert set(m["after"]) == set(m["before"]) == set(train_step.LABELS)
        assert min(m["after"].values()) >= -2e-7
        assert m["applied_norm"] <= .25 * m["ordinary_norm"] + 1e-8
        assert m["projected_norm"] <= m["raw_norm"] * (1 + 2e-7)
        applied += m["correction_norm"] > 0
    checkpoint = done["point"]["receipt"]
    assert sha(checkpoint["path"]) == checkpoint["sha256"]
    write(BASE / "verified_smoke.json", dict(utc=now(), plan=p["identity_sha256"], updates=16,
          constrained_updates=applied, gpu_job=job, checkpoint=checkpoint, restore_exact=True,
          training_clean_only=True, new_rollouts=0, sources={str(f):sha(f) for f in (runtime_proof,trace)}))
    print("INDEPENDENT_COMPONENT_PROJECTION_SMOKE", applied, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "smoke", "audit"))
    parser.add_argument("args", nargs="*")
    args = parser.parse_args()
    {"prepare": prepare, "smoke": smoke, "audit": audit}[args.stage](*args.args)
