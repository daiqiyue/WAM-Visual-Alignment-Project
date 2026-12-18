"""Compare first committed commands to the frozen clean policy at the same physical start."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from v375_current_spatial_envelope import readback
from .compare import BASE, POSE_ARM, POSE_RESULT, TRIAL


PAIRS = BASE.parent / "v367_clean_static_background/archived_background_pixel_diagnostic.json"
PHYSICAL_KEYS = ("post_warmup_simulator_state_sha256", "proprio_sha256", "instruction")


def first_actions(path, digest):
    assert readback.sha(path) == digest
    actions = np.load(path, allow_pickle=False)
    assert len(actions) >= 8 and actions.shape[1] == 7
    return actions[:8, :3].astype(float)


def run(snapshot, output):
    result = readback.read(snapshot)
    refs = {row["case_id"]: row for source, digest in result["native_reference_sources"].items()
            if readback.sha(Path(source)) == digest for row in readback.read(Path(source))["rows"]}
    assert len(refs) == 140
    pair_data = readback.read(PAIRS)
    assert pair_data["post_fit_diagnostic"] and not pair_data["candidate_changed_after_test"]
    pairs = {row["case_id"]: row["source_images"] for row in pair_data["raw_pairs"]}
    assert len(pairs) == 40
    assert readback.sha(POSE_RESULT) == result["pose_readback_sha256"]
    pose = {row["case"]: row for row in readback.read(POSE_RESULT)["rows"]}
    rows = []
    for row in result["rows"]:
        if row["category"] != "Background Textures":
            continue
        case = row["case"]
        old = refs[case]
        clean_case = f"clean_t{old['task_index']:02}_i{old['init_state_id']:02}"
        clean = refs[clean_case]
        assert all(clean[k]==old[k] for k in ("task_index", "init_state_id", "policy_seed", "checkpoint_sha256"))
        canonical = {}
        for source, digest in pairs[case].items():
            if source.endswith(".json"):
                path = Path(source)
                assert readback.sha(path) == digest
                canonical[path.stem] = readback.read(path)
        assert all(canonical[case][k] == canonical[clean_case][k] for k in PHYSICAL_KEYS)
        candidate_dir = TRIAL / "private_rollouts/rollouts/plus" / case
        assert readback.read(candidate_dir / "canonical_start_guard.json")["actual"] == canonical[case]
        clean_xyz = first_actions(Path(clean["metadata"]).with_name("actions.npy"), clean["executed_action_array_sha256"])
        paths = {"native_v184": (Path(old["metadata"]).with_name("actions.npy"), old["executed_action_array_sha256"]),
                 "pose_only": (POSE_ARM / "private_rollouts/rollouts/plus" / case / "actions.npy", pose[case]["actions_sha256"]),
                 "DINOv2": (candidate_dir / "actions.npy", row["actions_sha256"])}
        errors = {name: float(np.mean((first_actions(path, digest)-clean_xyz)**2)**.5)
                  for name, (path, digest) in paths.items()}
        rows.append(dict(case=case, clean_case=clean_case, first_eight_xyz_rms_from_clean=errors,
                         success=dict(native_v184=bool(old["success"]), pose_only=bool(pose[case]["success"]),
                                      DINOv2=row["success"])))
    assert rows
    scores = [row["first_eight_xyz_rms_from_clean"] for row in rows]
    comparison = {k: sum(x["DINOv2"]<x[k] for x in scores) for k in ("native_v184", "pose_only")}
    summary = dict(cases=len(rows), DINOv2_first_command_closer_to_clean=comparison,
                   median_first_eight_xyz_rms={k: float(np.median([x[k] for x in scores])) for k in scores[0]})
    proof = dict(scope="executed first eight commands planned at the same physical start; exposed diagnosis only",
                 source=str(snapshot), source_sha256=readback.sha(snapshot),
                 canonical_pairs_sha256=readback.sha(PAIRS), summary=summary, rows=rows)
    with output.open("x") as stream:
        json.dump(proof, stream, indent=2)
        stream.write("\n")
    print(summary, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.snapshot, args.output)
