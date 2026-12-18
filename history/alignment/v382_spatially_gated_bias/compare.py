"""Pair gated scores with native and ungated scores on completed cases."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from v375_current_spatial_envelope import readback
from v381_matched_reader_bands.compare import paired


BASE = Path(__file__).resolve().parent
ARM = "spatially_gated_bias"
UNGATED = BASE.parent/"v380_multiband_state_memory/complete_independent_20261122.json"
HISTORY = BASE.parent/"reports/native784_coverage_after_local_robust_20261122.json"


def compare(output,require_complete):
    with TemporaryDirectory(prefix="libero_spatial_gate_",dir="/tmp") as tmp:
        stage = Path(tmp)/"snapshot.json"
        with patch.multiple(readback,BASE=BASE,OUT=BASE/"development",ARM=ARM):
            readback.snapshot(stage)
        gated = readback.read(stage)
    if require_complete:
        assert gated["complete_development"] and gated["actual_completed"]==140
    original = readback.read(UNGATED)
    assert original["complete_development"] and gated["reference_sources"]==original["reference_sources"]
    related = readback.read(BASE/"first_action_verified.json")
    focus = {r["case"]:r for r in related["motivating_cases"]}
    baseline = {r["case"]:r for r in original["rows"]}
    native,ungated,outcome,lookup = {},{},{},{}
    for row in gated["rows"]:
        case = row["case"]
        ref = baseline[case]
        assert all(row[k]==ref[k] for k in ("task","category","anchor_success"))
        lookup[case] = {k:row[k] for k in ("task","category")}
        native[case],ungated[case],outcome[case] = ref["anchor_success"],ref["success"],row["success"]
    assessment = {"native_to_gated":paired(native,outcome,lookup),
                  "ungated_to_gated":paired(ungated,outcome,lookup),
                  "native_to_ungated":paired(native,ungated,lookup)}
    historical = readback.read(HISTORY)
    prior_failures = set().union(*(set(x["shared_failures_remaining"]) for x in historical["groups"].values()))
    assert len(prior_failures)==38
    shared = prior_failures & outcome.keys()
    findings = dict(scope="fixed exposed development, completed common cases only",
                    complete=gated["complete_development"],actual_completed=gated["actual_completed"],
                    comparisons=assessment,shared_failures_tested=len(shared),
                    previously_shared_recovered=sorted(k for k in shared if outcome[k]),
                    selected_light=[dict(case=k,native=native.get(k),ungated=ungated.get(k),gated=outcome.get(k),
                                         first_gated_matches_native=focus[k]["gated_matches_native"])
                                    for k in sorted(focus)],
                    sources={str(p):readback.sha(p) for p in (UNGATED,HISTORY,BASE/"first_action_verified.json")},
                    gated_rows=gated["rows"])
    with output.open("x") as stream:
        json.dump(findings,stream,indent=2)
        stream.write("\n")
    for arm,categories in assessment.items():
        print(arm,{k:(v["candidate_success"],v["reference_success"],v["cases"]) for k,v in categories.items()},flush=True)
    print(findings["selected_light"],"shared recoveries",findings["previously_shared_recovered"],flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--complete",action="store_true")
    args = p.parse_args()
    compare(args.output,args.complete)
