"""Check complete joint-subspace outcomes against historical shared failures."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

from v33.common import now, sha, write
from v375_current_spatial_envelope import readback


BASE = Path(__file__).resolve().parent
HISTORY = BASE.parent/"reports/native784_coverage_after_local_robust_20261122.json"
GATED = BASE.parent/"v382_spatially_gated_bias/complete_comparison_20261122.json"


def run(source,output):
    proof = readback.read(source)
    assert proof["complete"]
    history = readback.read(HISTORY)
    gated = readback.read(GATED)
    assert gated["complete"] and gated["actual_completed"]==140
    hardest = set(history["groups"]["plus"]["shared_failures_remaining"])
    old = set(gated["previously_shared_recovered"])
    assert len(hardest)==38 and len(old)==2 and old<=hardest
    by_cat = defaultdict(dict)
    decisions = {}
    all_case_keys = None
    for arm,receipt in proof["proofs"].items():
        rows = [r for r in receipt["rows"] if r["category"]!="Clean"]
        assert len(rows)==120 and receipt["complete_development"] and receipt["official_sha256"]
        keys = {r["case"] for r in rows}
        if all_case_keys is not None:
            assert all_case_keys==keys
        all_case_keys = keys
        hardest_rows = [r for r in rows if r["case"] in hardest]
        assert len(hardest_rows)==38 and all(not r["anchor_success"] for r in hardest_rows)
        def summary(rows):
            gained = [r["case"] for r in rows if r["success"] and not r["anchor_success"]]
            lost = [r["case"] for r in rows if r["anchor_success"] and not r["success"]]
            return dict(cases=len(rows),candidate_success=sum(r["success"] for r in rows),
                        native_success=sum(r["anchor_success"] for r in rows),gains=gained,losses=lost,
                        executed_actions_changed=sum(not r["same_entire_action_array"] for r in rows),
                        first_chunk_edited=sum(r["first_action_difference"] is not None and r["first_action_difference"]<8 for r in rows))
        for cat in {r["category"] for r in rows} | {"Plus"}:
            by_cat[cat][arm] = summary(rows if cat=="Plus" else [r for r in rows if r["category"]==cat])
        diagnostic = summary(hardest_rows)
        diagnostic["not_previously_recovered_by_gated_variant"] = sorted(set(diagnostic["gains"])-old)
        decisions[arm] = diagnostic
    assert len(decisions)==2
    prior_successes = {r["case"] for r in gated["gated_rows"] if r["category"]!="Clean" and r["success"]}
    candidate_union = set(prior_successes)
    for arm,receipt in proof["proofs"].items():
        candidate_union.update(r["case"] for r in receipt["rows"] if r["category"]!="Clean" and (r["success"] or r["anchor_success"]))
    assert candidate_union<=all_case_keys
    record = dict(utc=now(),scope="fixed exposed development; union is a retrospective diagnostic",
                  source_sha256=sha(source),history_sha256=sha(HISTORY),gated_sha256=sha(GATED),
                  paired=by_cat,hardest=decisions,retrospective_success_union=len(candidate_union),
                  historical_gated_recoveries=sorted(old))
    assert not output.exists()
    write(output,record)
    print({k:v for k,v in decisions.items()},flush=True)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path);cli.add_argument("output",type=Path)
    a=cli.parse_args(); run(a.source,a.output)
