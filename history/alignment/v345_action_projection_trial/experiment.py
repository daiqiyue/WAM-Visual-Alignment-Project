"""Run the fixed 750-update projection contrast after exact smoke recovery."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path

import numpy as np

from v33.common import allocation, digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v216_contact_direct.live_readback import json_lines
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import audit as spatial_audit, train
from v335_spatial_video_gradient_cap import experiment as capped
from v336_spatial_matched_750 import control
from v344_action_safe_spatial import experiment as projected


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
STAGE = 10750
STEPS = 750
SMOKE = 16
CONTROL = control.BASE / "GPU_7233434"
CAPPED = capped.BASE / "GPU_7233342_full/validation_10750.json"
PROOF = control.BASE / "paired_10750_capped.json"


def prepare():
    train.assert_training_allowed()
    common = train.checked()
    p = read(projected.PLAN)
    cap = read(capped.PLAN)
    early = read(PROOF)
    assert p["matched_capped_plan"] == cap["identity_sha256"]
    assert all(sha(f) == h for f, h in p["sources"].items())
    assert all(sha(f) == h for f, h in early["sources"].items())
    assert early["clean_only"] and early["same_budget"] == STEPS
    for field in ("schedule", "validation_indices", "checkpoint", "coefficient", "protocol"):
        assert p[field] == cap[field] == common[field]
    prefix = p["schedule"][:STEPS]
    assert len({s["window"]["episode_index"] for s in prefix}) == 308
    assert all(r["window"]["split"] == "train" for r in prefix)
    files = (Path(__file__), BASE / "GPU.sbatch", BASE / "CPU.sbatch", projected.PLAN, capped.PLAN,
             PROOF, CAPPED, CONTROL / "validation_dinov2.json", CONTROL / "completed.json")
    record = dict(utc=now(), original_clean_only=True, teacher_only_in_loss=True,
                  no_plus_for_fit_or_admission=True, ordinary_update_schedule=prefix,
                  checkpoint=p["checkpoint"], validation_indices=p["validation_indices"],
                  smoke_plan=p["identity_sha256"], cap_plan=cap["identity_sha256"], protocol=p["protocol"],
                  cases=p["cases"], added_updates=STEPS, resident_original_784=True,
                  clean_challenge_for_direct_development=dict(action_vs_cap_max_ratio=1.03,
                      spatial_vs_native_max_ratio=.95, require_strict_negative_spatial_delta95_upper=True),
                  sources={str(f): sha(f) for f in files})
    record["identity_sha256"] = digest(record)
    assert not PLAN.exists()
    write(PLAN, record)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k: v for k, v in p.items() if k != "identity_sha256"})
    assert all(sha(f) == h for f, h in p["sources"].items())
    assert p["original_clean_only"] and p["no_plus_for_fit_or_admission"]
    return p


def load_smoke(job):
    slurm_done(job)
    proof = read(projected.BASE / "verified_smoke.json")
    assert proof["job"] == job and proof["actual_updates"] == SMOKE and proof["optimizer_and_actions_restore"]
    assert proof["projected_updates"] > 0, "No observed opposing gradient in the matched smoke"
    assert all(sha(f) == h for f, h in proof["sources"].items())
    directory = projected.BASE / f"GPU_{job}_smoke"
    result = read(directory / "completed.json")
    assert result["point"]["receipt"] == proof["checkpoint"]
    assert result["point"]["step"] == 10000 + SMOKE and result["restore_exact"]
    return directory, result


def run(smoke_job):
    import torch
    from v6.data import Windows
    from v34.verify_training import same_values
    from v67_arps.utils import fingerprint
    from v92_checkpoint_io.checkpoint import load, save
    from v98_native_relation_qualification.qualify import state
    from v124_future_noise_medoid import screen
    from v168_clean_object_motion_alignment.qualify import optimizer

    train.assert_training_allowed()
    node = allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    smoke, initial = load_smoke(smoke_job)
    smoke_plan = read(projected.PLAN)
    assert smoke_plan["identity_sha256"] == p["smoke_plan"] == initial["plan"]
    out = BASE / f"GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    targets = train.teacher_model()
    runtime = screen.restore(out / "runtime", screen.checked())
    opt = optimizer(runtime)
    point = initial["point"]
    assert load(point["receipt"], runtime, smoke_plan, opt)["step"] == 10000 + SMOKE
    assert fingerprint(runtime.model) == point["fingerprint"] and runtime.teacher is None
    data = Windows("train")
    trace = out / "updates.jsonl"
    prefix = json_lines(smoke / "updates.jsonl")
    assert len(prefix) == SMOKE and sha(smoke / "weight.json") == initial["weight_sha256"]
    weight = read(smoke / "weight.json")["weight"]
    specs = p["ordinary_update_schedule"]
    with trace.open("x", buffering=1) as report:
        for row, spec in zip(prefix, specs[:SMOKE], strict=True):
            assert data.at(spec["window"])["key"] == row["key"] == spec["key"]
            report.write(json.dumps(row) + "\n")
        for spec in specs[SMOKE:]:
            row = projected.step(runtime, opt, data, spec, targets, weight, True)
            report.write(json.dumps(row) + "\n")
            if row["step"] % 50 == 0:
                print("PROJECTED_REAL_UPDATE", row["step"] - 10000, flush=True)
    coverage = data.coverage_report()
    assert coverage["split"] == "train" and coverage["unique_episodes"] == 308
    validation = out / "validation_10750.json"
    clean = train.validate(runtime, targets, p)
    assert len(clean) == 142
    write(validation, clean)
    sample = Windows("validation").get(0)["current"]
    command = runtime.predict_action(sample, 19)
    receipt = save(out / "checkpoint_10750.pt.gz", runtime, opt, STAGE, coverage, p)
    saved = state(runtime, opt)
    assert load(receipt, runtime, p, opt)["step"] == STAGE and same_values(state(runtime, opt), saved)
    assert np.array_equal(runtime.predict_action(sample, 19), command)
    write(out / "completed.json", dict(utc=now(), plan=p["identity_sha256"], node=node["NodeList"],
          smoke_job=smoke_job, actual_updates=STEPS, new_updates_in_this_job=STEPS-SMOKE,
          original_clean_only=True, teacher_outside_inference=True, checkpoint=dict(step=STAGE,
          receipt=receipt, fingerprint=fingerprint(runtime.model), full_restore_exact=True),
          coverage=coverage, sources={str(f): sha(f) for f in (trace, validation)}))


def verify(job):
    slurm_done(job)
    p = checked()
    out = BASE / f"GPU_{job}"
    completion = out / "completed.json"
    result = read(completion)
    assert result["plan"] == p["identity_sha256"] and result["actual_updates"] == STEPS
    assert result["original_clean_only"] and result["teacher_outside_inference"]
    assert result["coverage"]["unique_episodes"] == 308 and result["coverage"]["split"] == "train"
    point = result["checkpoint"]
    assert point["full_restore_exact"] and point["step"] == STAGE
    assert sha(point["receipt"]["path"]) == point["receipt"]["sha256"]
    assert all(sha(f) == h for f, h in result["sources"].items())
    smoke, _ = load_smoke(result["smoke_job"])
    rows = json_lines(out / "updates.jsonl")
    assert len(rows) == STEPS and rows[:SMOKE] == json_lines(smoke / "updates.jsonl")
    for row, spec in zip(rows, p["ordinary_update_schedule"], strict=True):
        assert (row["step"], row["key"]) == (spec["index"]+1, spec["key"])
    geometry = [r["projection"] for r in rows[3:]]
    for g in geometry:
        assert g["action_inner_after"] >= -g["tolerance"]
        assert (g["coefficient"] > 0) == (g["action_inner_before"] < 0)
        assert g["auxiliary_applied"] <= g["ordinary"] * .25 + 1e-8
    current = read(out / "validation_10750.json")
    native = spatial_audit.compare(current, read(CONTROL / "validation_dinov2.json"))
    cap = spatial_audit.compare(current, read(CAPPED))
    gate = p["clean_challenge_for_direct_development"]
    admitted = (
        all(cap[k]["candidate"] <= gate["action_vs_cap_max_ratio"] * cap[k]["reference"] for k in ("mae", "first_four"))
        and native["spatial"]["candidate"] <= gate["spatial_vs_native_max_ratio"] * native["spatial"]["reference"]
        and native["spatial"]["delta95"][1] < 0
    )
    destination = BASE / "verified.json"
    assert not destination.exists()
    write(destination, dict(utc=now(), plan=p["identity_sha256"], job=job, steps=STEPS, held_episodes=71,
          held_windows=142, projected_updates=sum(g["coefficient"] > 0 for g in geometry),
          comparisons=dict(native=native, cap=cap), admit_direct_development=admitted,
          clean_only_admission=True, checkpoint=point, no_rollouts=True,
          sources={str(completion): sha(completion), **result["sources"]}))
    print("VERIFIED_PROJECTION_CONTRAST", native, cap, admitted, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run", "verify"))
    parser.add_argument("job", nargs="?")
    arguments = parser.parse_args()
    if arguments.stage == "prepare":
        prepare()
    else:
        {"run": run, "verify": verify}[arguments.stage](arguments.job)
