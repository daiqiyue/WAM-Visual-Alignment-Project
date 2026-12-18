"""Recount verified closed-loop trials and compare the two equal-rank interventions."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from v375_current_spatial_envelope import readback
from v381_matched_reader_bands.compare import paired


BASE = Path(__file__).resolve().parent
ARMS = ("action_subspace", "variance_subspace")


def run(target, require_complete):
    outcomes, descriptions, native, plans, receipts = {}, {}, {}, {}, {}
    with TemporaryDirectory(prefix="researcher_joint_span_",dir="/tmp") as scratch:
        for arm in ARMS:
            root = BASE/arm
            out = root/"development"
            folder = out/arm
            if not (folder/"budget.json").is_file():
                continue
            proof_file = Path(scratch)/f"{arm}.json"
            with patch.multiple(readback,BASE=root,OUT=out,ARM=arm):
                readback.snapshot(proof_file)
            proof = readback.read(proof_file)
            plan = readback.read(folder/"plan.json")
            plans[arm] = plan
            outcomes[arm] = {}
            for row in proof["rows"]:
                case = row["case"]
                info = dict(task=row["task"],category=row["category"])
                assert descriptions.setdefault(case,info)==info
                assert native.setdefault(case,row["anchor_success"])==row["anchor_success"]
                outcomes[arm][case] = row["success"]
            result_file = out/"paired.json"
            if result_file.is_file():
                official = readback.read(result_file)
                actual = {r["case_id"]:(r["success"],r["executed_action_array_sha256"]) for r in official["rows"][arm]}
                assert actual=={r["case"]:(r["success"],r["actions_sha256"]) for r in proof["rows"]}
                proof["official_sha256"] = readback.sha(result_file)
            receipts[arm] = proof
    if len(plans)==2:
        a,b = (plans[k] for k in ARMS)
        assert all(a[k]==b[k] for k in ("cases","protocol","renderer","replan_steps","point"))
        assert receipts[ARMS[0]]["reference_sources"]==receipts[ARMS[1]]["reference_sources"]
    complete = all(arm in receipts and receipts[arm]["complete_development"] and receipts[arm].get("official_sha256")
                   for arm in ARMS)
    if require_complete:
        assert complete
    stats = {f"{arm}_vs_native_v184":paired(native,data,descriptions) for arm,data in outcomes.items()}
    if len(outcomes)==2:
        stats["action_vs_variance_same_cases"] = paired(outcomes[ARMS[1]],outcomes[ARMS[0]],descriptions)
    result = dict(scope="fixed exposed development cases, outcome pairs limited to actual completed trials",
                  complete=complete, comparisons=stats, proofs=receipts)
    with target.open("x") as handle:
        json.dump(result,handle,indent=2); handle.write("\n")
    print({k:{cat:(r["candidate_success"],r["reference_success"],r["cases"]) for cat,r in v.items()}
           for k,v in stats.items()},flush=True)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--complete",action="store_true")
    args=cli.parse_args()
    run(args.output,args.complete)
