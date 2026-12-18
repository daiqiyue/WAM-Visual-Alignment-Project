"""Compare the saved first command before any paired rollout can diverge."""

import hashlib
import json
from statistics import median

import numpy as np

from compare_warm_baseline import ALIGNMENT, CASES, COHORT, REFERENCE, gather, rms


def main():
    names = (
        REFERENCE,
        "learned32_none",
        "learned32_current",
        "learned32_future",
        "warm784_20k",
        "scratch_multilayer_20k",
    )
    groups = {}
    source_sha256 = {}
    for name in names:
        relative_path, arm = COHORT[name]
        source = ALIGNMENT / relative_path
        groups[name] = gather(source, arm)
        source_sha256[relative_path] = hashlib.sha256(source.read_bytes()).hexdigest()

    reference = groups[REFERENCE]
    summary = {}
    cases = []
    for name, group in groups.items():
        pairs = []
        for case in sorted(CASES):
            metadata, start, commands, actions_hash = group[case]
            ref_metadata, ref_start, ref_commands, _ = reference[case]
            assert start == ref_start, (name, case)
            if name == "learned32_none":
                assert metadata["checkpoint_sha256"] == ref_metadata["checkpoint_sha256"]
            delta = commands[0] - ref_commands[0]
            pairs.append(dict(
                case_id=case,
                success=metadata["success"],
                reference_success=ref_metadata["success"],
                first_translation_rms=rms(delta[:3]),
                first_rotation_rms=rms(delta[3:6]),
                first_gripper_changed=bool(delta[6]),
                actions_file_sha256=actions_hash,
            ))
        cases.extend(dict(setting=name, **pair) for pair in pairs)
        summary[name] = dict(
            clean_successes=sum(pair["success"] for pair in pairs),
            failed_to_success_after_restoring_native=sum(
                not pair["success"] and pair["reference_success"] for pair in pairs
            ) if name == "learned32_none" else None,
            translation_changed_cases=sum(pair["first_translation_rms"] > 0 for pair in pairs),
            rotation_changed_cases=sum(pair["first_rotation_rms"] > 0 for pair in pairs),
            gripper_changed_cases=sum(pair["first_gripper_changed"] for pair in pairs),
            median_first_translation_rms=median(pair["first_translation_rms"] for pair in pairs),
            median_first_rotation_rms=median(pair["first_rotation_rms"] for pair in pairs),
        )

    print(json.dumps(dict(
        description="Only command index zero. Simulator command units, RMS over the three axes.",
        reference=REFERENCE,
        paired_cases_per_setting=len(CASES),
        first_block_planner_hashes_verified=len(cases),
        source_sha256=source_sha256,
        settings=summary,
        pairs=cases,
    ), indent=2))


if __name__ == "__main__":
    main()
