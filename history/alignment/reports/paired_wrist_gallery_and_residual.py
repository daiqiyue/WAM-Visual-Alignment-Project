"""Independently pair accepted clean/Plus prefixes with the appropriate native weights."""

from pathlib import Path

import numpy as np

from v33.common import ROOT, now, sha, write
from v216_contact_direct.live_readback import json_lines
from v224_pose_surface_prior.paired_progress import ANCHOR, IDENTITY, NATIVE, load_proofs
from v227_clean_metric_geometry.depth import read
from v253_dino_wrist_action_bias.paired_prefix import state_and_command, summarize
from v259_gallery_attention.development import instruction_index, instruction_key
from v259_gallery_attention import probe


BASE = ROOT / "alignment"


def paired(folder, baseline, gallery):
    directory = BASE / folder / "development"
    candidate, plan, evidence = load_proofs(directory)
    native, native_plan, sources = load_proofs(baseline)
    assert len(native) == 140 and native_plan["cases"] == plan["cases"] and native_plan["protocol"] == plan["protocol"]
    assert set(candidate) == set(plan["cases"][:len(candidate)])
    names = instruction_index() if gallery else {}
    coverage = probe.checked()["gallery_episode_coverage"] if gallery else {}
    rows = []
    for case in plan["cases"][:len(candidate)]:
        align, ref = candidate[case], native[case]
        assert all(align[k] == ref[k] for k in (*IDENTITY, "perturbation"))
        f, state, cmd, chunks, latency = state_and_command(align)
        _, original, expected, reference_chunks, reference_latency = state_and_command(ref)
        assert state == original and chunks[0]["video_seed"] == reference_chunks[0]["video_seed"]
        active = None
        fallback = None
        exact = align["executed_action_array_sha256"] == ref["executed_action_array_sha256"]
        if gallery:
            assert align["checkpoint_sha256"] == ref["checkpoint_sha256"]
            log = f / "workspace_prior_trace.jsonl"
            trace = json_lines(log)
            sources[str(log)] = sha(log)
            task = names[instruction_key(state["instruction"])]
            assert [r["chunk"] for r in trace] == list(range(len(chunks)))
            assert all(r["training_task_index"] == task and r["support_count"] == min(5, coverage[str(task)]) for r in trace)
            fallback = not coverage[str(task)]
            if fallback:
                assert all(r["cells"] == r["reader_calls"] == r["offset_span"] == 0 for r in trace)
            else:
                assert all(r["cells"] == 196 and r["reader_calls"] == 32 and 0 < r["offset_span"] <= .694 for r in trace)
            active = sum(r["reader_calls"] == 32 for r in trace)
        rows.append(dict({k: ref[k] for k in IDENTITY}, native=ref["success"], candidate=align["success"],
                         first_chunk_differs=not np.array_equal(cmd, expected),
                         first_four_xyz_rms=float(np.sqrt(np.mean(np.square(cmd[:4, :3]-expected[:4, :3])))),
                         native_case_median_s=reference_latency, candidate_case_median_s=latency, biased_chunks=active or 0,
                         candidate_steps=align["steps"], native_steps=ref["steps"], gallery_fallback=fallback,
                         entire_command_file_exact=exact))
    summary = {}
    for label in ("Clean", "plus", "Light Conditions", "Background Textures", "Sensor Noise"):
        scope = [r for r in rows if label in (r["category"], r["suite"])]
        if scope:
            fallback = [r for r in scope if r["gallery_fallback"]]
            summary[label] = dict(**summarize(scope), fallback_cases=len(fallback),
                                  fallback_exact_trajectories=sum(r["entire_command_file_exact"] for r in fallback))
    return dict(rows=rows, metrics=summary, sources={**sources, **evidence}, protocol=plan["protocol"])


def main():
    arms = [("gallery", "v259_gallery_attention", ANCHOR.parent, True),
            ("residual_15k", "v248_wrist_target_residual", NATIVE, False)]
    prefix = "wrist_gallery_residual_prefix"
    mass = "v263_wrist_mass_preserving"
    if (BASE / mass / "development/verified_shard0.json").exists():
        arms.append(("gallery_mass_preserving", mass, ANCHOR.parent, True))
        prefix = "wrist_readout_comparison_prefix"
    results = {label: paired(folder, ref, gallery) for label, folder, ref, gallery in arms}
    readout_pair = None
    if len(arms) == 3:
        old = results["gallery"]["rows"]
        new = results["gallery_mass_preserving"]["rows"]
        common = min(len(old), len(new))
        pairs = []
        for a, b in zip(old[:common], new[:common], strict=True):
            assert all(a[k] == b[k] for k in IDENTITY) and a["native"] == b["native"]
            pairs.append({**{k: a[k] for k in IDENTITY}, "old_gallery": a["candidate"], "mass_preserving": b["candidate"]})
        readout_pair = {name: dict(cases=len(scope), original=sum(r["old_gallery"] for r in scope),
                                   mass_preserving=sum(r["mass_preserving"] for r in scope),
                                   gains=sum(r["mass_preserving"] > r["old_gallery"] for r in scope),
                                   regressions=sum(r["mass_preserving"] < r["old_gallery"] for r in scope))
                        for name in ("Clean", "plus", "Light Conditions", "Background Textures", "Sensor Noise")
                        if (scope := [r for r in pairs if name in (r["category"], r["suite"])])}
    count = "_".join(str(len(results[label]["rows"])) for label, *_ in arms)
    path = Path(__file__).with_name(f"{prefix}_{count}.json")
    if not path.exists():
        write(path, dict(utc=now(), scope="independently accepted fixed exposed development prefix", results=results,
                         paired_gallery_readouts=readout_pair))
    print(path, {k: v["metrics"] for k, v in results.items()}, flush=True)


if __name__ == "__main__":
    main()
