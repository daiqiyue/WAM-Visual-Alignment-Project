"""Read back actual filter activation, action differences, and paired outcome changes."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v33.common import now,sha,write
from v367_clean_static_background import readback
from v381_matched_reader_bands.compare import paired


HISTORY = Path(__file__).resolve().parent.parent/"reports/native784_coverage_after_local_robust_20261122.json"


def run(base,arm,target,require_complete):
    out = base/"development"
    with TemporaryDirectory(prefix="researcher_pixel_filter_audit_",dir="/tmp") as work:
        snapshot=Path(work)/"snapshot.json"
        with patch.multiple(readback,BASE=base,OUT=out,ARM=arm):
            readback.readback(snapshot)
        evidence=json.loads(snapshot.read_text())
    if require_complete:
        assert evidence["complete_development"]
    receipts={r["case_id"]:r for src in evidence["reference_sources"] for r in json.loads(Path(src).read_text())["rows"]}
    groups=defaultdict(list);recorded=[]
    native,candidate,lookup={},{},{}
    for row in evidence["rows"]:
        case=row["case"]; group=row["category"]; before=receipts[case]
        folder=out/arm/"private_rollouts/rollouts"/before["suite"]/case
        log=folder/"external_correction_trace.jsonl"
        assert sha(log)==row["correction_trace_sha256"]
        trace=[json.loads(line) for line in log.read_text().splitlines()]
        elapsed=json.loads((folder/"policy_timing.json").read_text())["seconds"]
        assert len(elapsed)==len(trace) and np.isfinite(elapsed).all() and min(elapsed)>0
        modified=[i for i,r in enumerate(trace) if r["changed_external_pixels"]]
        assert len(modified)==row["edited_blocks"]
        assert all(any(trace[i]["active"]) and 0<trace[i]["changed_external_pixels"]<=256*256 for i in modified)
        baseline=np.load(Path(before["metadata"]).with_name("actions.npy"),allow_pickle=False)
        result=np.load(folder/"actions.npy",allow_pickle=False)
        first=next((i for i,(a,b) in enumerate(zip(baseline,result)) if not np.array_equal(a,b)),None)
        if first is not None:
            assert modified and first//8>=modified[0]
        if not modified:
            assert row["same_entire_array"]
        record=dict(row,first_filter_chunk=modified[0] if modified else None,first_changed_action_index=first,
                    intervention_flags=np.sum([r["active"] for r in trace],axis=0).tolist(),
                    correction_pixels=sum(r["changed_external_pixels"] for r in trace),
                    total_chunks=len(trace),action_median_ms=1000*float(np.median(elapsed)))
        recorded.append(record); groups[group].append(record)
        if group!="Clean":
            groups["Plus"].append(record)
        native[case],candidate[case]=row["reference_success"],row["success"]
        lookup[case]=dict(task=row["task"],category=group)
    subsets={}
    for category,rows in groups.items():
        edited=[r for r in rows if r["edited_blocks"]]
        subsets[category]=dict(triggered=readback.block(edited) if edited else {"cases":0},
                               recorded_actions=sum(r["total_chunks"] for r in rows),
                               triggered_action_chunks=sum(r["edited_blocks"] for r in rows),
                               median_of_trial_action_ms=float(np.median([r["action_median_ms"] for r in rows])))
    hardest=set(json.loads(HISTORY.read_text())["groups"]["plus"]["shared_failures_remaining"])
    verified=hardest & candidate.keys()
    assert all(not native[k] for k in verified)
    report=dict(utc=now(),scope="fixed exposed development cases",candidate=arm,
                complete=evidence["complete_development"],actual=evidence["actual_completed"],
                matched=paired(native,candidate,lookup) if recorded else {},activation=subsets,
                historical_common_failures=dict(tested=len(verified),recovered=sorted(k for k in verified if candidate[k])),
                source_plan=evidence["fixed_evaluation_plan"],source_native=evidence["reference_sources"],rows=recorded)
    source=out/"paired.json"
    if source.is_file():
        official=json.loads(source.read_text())
        official_rows={r["case_id"]:(r["success"],r["executed_action_array_sha256"]) for r in official["rows"][arm]}
        assert official_rows=={r["case"]:(r["success"],r["action_file_sha256"]) for r in recorded}
        report["official_sha256"]=sha(source)
    if require_complete:
        assert "official_sha256" in report
    assert not target.exists();write(target,report)
    print({k:(v["candidate_success"],v["reference_success"],v["cases"],subsets[k]["triggered"]["cases"])
           for k,v in report["matched"].items()},flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__);cli.add_argument("directory",type=Path);cli.add_argument("arm")
    cli.add_argument("output",type=Path);cli.add_argument("--complete",action="store_true")
    a=cli.parse_args();run(a.directory.resolve(),a.arm,a.output,a.complete)
