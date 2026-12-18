"""Read the fixed detectors' trigger predictions from all verified action tapes."""
from argparse import ArgumentParser
from pathlib import Path

from analyze_causal import collect, sampled_values
from continue_native import filehash, read, write
from gate import pick_switch
from run import LOCK


def compare(verified, paths, out):
    evidence = read(verified)
    plan = read(LOCK)
    records, files = collect(paths, plan, "branches")
    assert files == evidence["sources"] and set(records) == set(plan["cases"])
    decisions = {}
    for name in ("original", "live_goal"):
        rows = {}
        for key, (record, _) in records.items():
            sampled_values(record, key, plan)
            samples = record["branches"][name]["samples"]
            row = {a: pick_switch(samples, a, plan["thresholds"][a]["threshold"]) for a in ("pose", "visual")}
            rows[key] = row
        differences = {k: v for k, v in rows.items() if v["pose"] != v["visual"]}
        decisions[name] = dict(same_switch=len(rows) - len(differences), differences=differences, all=rows)
    write(out, dict(probe_verification=filehash(verified), cases=len(records), decisions=decisions,
                    protected_cases_read=0))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("verified", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    compare(args.verified, args.runs, args.out)
