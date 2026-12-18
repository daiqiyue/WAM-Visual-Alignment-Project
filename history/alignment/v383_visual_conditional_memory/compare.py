"""Verify completed DINO-conditioned trials and summarize the matched controls."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v375_current_spatial_envelope import readback
from v381_matched_reader_bands.compare import paired


BASE = Path(__file__).resolve().parent
OUT = BASE / "development"
ARM = "dino_visual_residual"
TRIAL = OUT / ARM
POSE = BASE.parent / "v380_multiband_state_memory"
POSE_ARM = POSE / "development/multiband_state_memory"
POSE_RESULT = POSE / "complete_independent_20261122.json"
SHARED_FAILURES = BASE.parent / "reports/native784_coverage_after_local_robust_20261122.json"


def live_timing(folder, case):
    trace_file = folder / "spatial_envelope_trace.jsonl"
    assert readback.sha(trace_file) == case["trace_sha256"]
    trace = [json.loads(line) for line in trace_file.read_text().splitlines()]
    timing_file = folder / "policy_timing.json"
    timing = readback.read(timing_file)
    assert timing["online_teacher"] is True and timing["online_encoder"] == "DINOv2"
    encoder = np.array([chunk["online_dinov2_seconds"] for chunk in trace], dtype=float)
    action = np.array(timing["seconds"], dtype=float)
    assert encoder.shape == action.shape == (len(trace),)
    assert np.isfinite(encoder).all() and np.isfinite(action).all()
    assert (encoder > 0).all() and (encoder <= action).all()
    assert all(not chunk["visual_supported"] or chunk["state_supported"] for chunk in trace)
    return trace, encoder, action, readback.sha(timing_file)


def compare_actions(candidate, pose, row, ref):
    current_path, pose_path = candidate / "actions.npy", pose / "actions.npy"
    assert readback.sha(current_path) == row["actions_sha256"]
    assert readback.sha(pose_path) == ref["actions_sha256"]
    current, baseline = [np.load(path, allow_pickle=False) for path in (current_path, pose_path)]
    common = min(len(current), len(baseline))
    assert common >= 8
    first_diff = next((j for j in range(common) if not np.array_equal(current[j], baseline[j])), None)
    first_translation = current[:8, :3].astype(float) - baseline[:8, :3].astype(float)
    return dict(first_action_difference_from_pose=first_diff,
                same_entire_action_array_as_pose=bool(np.array_equal(current, baseline)),
                first_planned_chunk_xyz_rms_from_pose=float(np.mean(first_translation**2)**.5))


def summarize(rows):
    if not rows:
        return {}
    enc, act = [np.concatenate([r[key] for r in rows]) for key in ("encoder", "action")]
    return dict(cases=len(rows), action_chunks=len(act),
                pose_supported_chunks=sum(r["pose_supported_chunks"] for r in rows),
                visual_supported_chunks=sum(r["visual_supported_chunks"] for r in rows),
                pose_unsupported_cases=sum(r["pose_supported_chunks"]==0 for r in rows),
                visual_unsupported_cases=sum(r["visual_supported_chunks"]==0 for r in rows),
                matched_pose_first_chunks_changed=sum(r["first_action_difference_from_pose"] is not None
                                                      and r["first_action_difference_from_pose"]<8 for r in rows),
                matched_pose_action_sequences_identical=sum(r["same_entire_action_array_as_pose"] for r in rows),
                pose_supported_but_visual_fallback_chunks=sum(r["pose_supported_chunks"]-r["visual_supported_chunks"]
                                                              for r in rows),
                encoder_ms_p50_p95=(1000*np.quantile(enc,[.5,.95])).tolist(),
                total_action_ms_p50_p95=(1000*np.quantile(act,[.5,.95])).tolist())


def verify_official(plan, receipts, contrast):
    path = OUT / "paired.json"
    official = readback.read(path)
    registry = readback.read(OUT / "registry.json")
    assert official["registry"] == registry["identity_sha256"]
    assert registry["arms"][ARM]["identity_sha256"] == plan["identity_sha256"]
    expected = {row["case_id"]: row for row in official["rows"][ARM]}
    assert expected.keys() == {row["case"] for row in receipts}
    for row in receipts:
        signed = expected[row["case"]]
        assert (row["success"], row["metadata_sha256"], row["actions_sha256"]) == (
            signed["success"], signed["metadata_sha256"], signed["executed_action_array_sha256"])
    for category, stats in contrast.items():
        ref = official["results"]["OOD" if category == "Plus" else category]
        assert ref["cases"] == stats["cases"]
        assert ref["success"] == {ARM: stats["candidate_success"], "v184": stats["reference_success"]}
        assert sorted(ref["paired_outcomes"]["wins"]) == sorted(stats["gains"])
        assert sorted(ref["paired_outcomes"]["losses"]) == sorted(stats["losses"])
    return readback.sha(path)


def run(target, require_complete):
    with TemporaryDirectory(prefix="libero_dino_audit_", dir="/tmp") as scratch:
        prefix = Path(scratch) / "verified.json"
        with patch.multiple(readback, BASE=BASE, OUT=OUT, ARM=ARM):
            readback.snapshot(prefix)
        current = readback.read(prefix)
    if require_complete:
        assert current["complete_development"]
    plan = readback.read(TRIAL / "plan.json")
    pose_plan = readback.read(POSE_ARM / "plan.json")
    assert plan["pose_bank_sha256"] == pose_plan["atlas_sha256"]
    assert all(plan[key] == pose_plan[key] for key in ("cases", "protocol", "replan_steps", "renderer"))
    pose = readback.read(POSE_RESULT)
    assert pose["complete_development"] and len(pose["rows"]) == len(plan["cases"]) == 140
    assert pose["fixed_protocol"] == pose_plan["identity_sha256"]
    assert pose["reference_sources"] == current["reference_sources"]
    by_case = {row["case"]: row for row in pose["rows"]}
    lookup, native, pose_only, candidate, groups, receipts = {}, {}, {}, {}, defaultdict(list), []
    for row in current["rows"]:
        case, category = row["case"], row["category"]
        suite = "clean" if category == "Clean" else "plus"
        ref = by_case[case]
        assert all(row[key] == ref[key] for key in ("task", "category", "anchor_success"))
        lookup[case] = dict(task=row["task"], category=category)
        native[case], pose_only[case], candidate[case] = row["anchor_success"], ref["success"], row["success"]
        folder = TRIAL / "private_rollouts/rollouts" / suite / case
        pose_folder = POSE_ARM / "private_rollouts/rollouts" / suite / case
        trace, encoder, action, timing_sha = live_timing(folder, row)
        effects = compare_actions(folder, pose_folder, row, ref)
        first_support = next((j for j, chunk in enumerate(trace) if chunk["visual_supported"]), None)
        first_diff = effects["first_action_difference_from_pose"]
        if first_diff is not None:
            assert first_support is not None and first_diff//8 >= first_support, case
        receipt = dict(pose_supported_chunks=sum(x["state_supported"] for x in trace),
                       visual_supported_chunks=sum(x["visual_supported"] for x in trace),
                       first_visual_supported_chunk=first_support)
        receipts.append(dict(row, pose_only_success=ref["success"], timing_sha256=timing_sha,
                             **receipt, **effects))
        values = dict(receipt, **effects, encoder=encoder, action=action)
        groups[category].append(values)
        if category != "Clean":
            groups["Plus"].append(values)
    contrasts = {"relative_to_native_v184": paired(native, candidate, lookup),
                 "relative_to_pose_only_v380": paired(pose_only, candidate, lookup)}
    timing = {category: summarize(rows) for category, rows in groups.items()}
    historical = readback.read(SHARED_FAILURES)
    shared = {}
    verified_by_case = {row["case"]: row for row in receipts}
    for category, record in historical["groups"].items():
        cases = set(record["shared_failures_remaining"])
        tested = sorted(cases & candidate.keys())
        assert all(not native[case] for case in tested)
        first_differences = [verified_by_case[case]["first_action_difference_from_pose"] for case in tested]
        shared[category] = dict(fixed_total=len(cases), verified=len(tested),
                                matched_pose_first_chunks_changed=sum(j is not None and j<8 for j in first_differences),
                                recovered=[case for case in tested if candidate[case]])
    official_sha = None
    if current["complete_development"] and (require_complete or (OUT / "paired.json").is_file()):
        official_sha = verify_official(plan, receipts, contrasts["relative_to_native_v184"])
    result = dict(scope="fixed exposed LIBERO-10 and LIBERO-Plus development cases",
                  completed=current["actual_completed"], complete=current["complete_development"],
                  clean_training_only=plan["original_clean_only"],
                  exploratory_feature_gate_override=plan["exploratory_override_of_clean_feature_screen"],
                  trial_plan=current["fixed_protocol"], pose_plan=pose["fixed_protocol"],
                  pose_readback_sha256=readback.sha(POSE_RESULT),
                  official_comparison_sha256=official_sha,
                  native_reference_sources=current["reference_sources"],
                  shared_failure_readback_sha256=readback.sha(SHARED_FAILURES),
                  paired=contrasts, timing=timing, shared_failures=shared, rows=receipts)
    with target.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print({k: {c: (r["candidate_success"], r["reference_success"], r["cases"])
               for c, r in stat.items()} for k, stat in contrasts.items()}, flush=True)
    print(timing, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("target", type=Path)
    cli.add_argument("--complete", action="store_true")
    args = cli.parse_args()
    run(args.target, args.complete)
