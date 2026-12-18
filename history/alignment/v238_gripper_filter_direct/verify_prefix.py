"""Audit only the filter rollout shards already accepted by the real evaluator."""

from collections import Counter
from pathlib import Path
import json

from v33.common import now, sha, write
from v224_pose_surface_prior.paired_progress import ANCHOR, IDENTITY, load_proofs, read


BASE = Path(__file__).resolve().parent / "development"


def trace(path):
    return [json.loads(r) for r in path.read_text().splitlines()]


def run():
    accepted, plan, sources = load_proofs(BASE)
    old = read(ANCHOR)
    assert old["complete_protocol"] and old["protocol"] == plan["protocol"]
    assert old["checkpoints"]["candidate"] == plan["point"]["receipt"]["sha256"]
    assert [r["case_id"] for r in old["rows"]] == plan["cases"]
    assert set(accepted) == set(plan["cases"][:len(accepted)])
    results = []
    for baseline in old["rows"]:
        case = baseline["case_id"]
        if case not in accepted:
            continue
        tested = accepted[case]
        assert all(baseline[k] == tested[k] for k in IDENTITY)
        root = Path(tested["metadata"]).parent
        reference = Path(baseline["candidate_video"]).parent
        assert read(root/"canonical_start_guard.json")["actual"] == read(reference/"canonical_start_guard.json")["actual"]
        assert read(root/"reset.json")["gripper_filter_history_cleared"]
        a,b = (trace(root/path) for path in ("gripper_filter_trace.jsonl", "action_trace.jsonl"))
        assert len(a) == len(b) == (tested["steps"]+7)//8
        active = []
        for i,(x,y) in enumerate(zip(a,b,strict=True)):
            assert x["chunk"] == y["chunk"] == i and x["planned_sha256"] == y["action_sha256"]
            assert bool(x["changed"]) == (x["planned_sha256"] != x["original_sha256"])
            active.extend(i*8+j for j in x["changed"] if i*8+j < tested["steps"])
        before,after = reference/"actions.npy",root/"actions.npy"
        unchanged = sha(before) == sha(after)
        results.append(dict({k:tested[k] for k in IDENTITY}, base=baseline["candidate"], filter=tested["success"],
                            original_steps=baseline["candidate_steps"], filtered_steps=tested["steps"],
                            audited_action_chunks=len(a), actually_executed_edits=len(active),
                            first_executed_edit_index0=min(active) if active else None,
                            commands_byte_identical_to_reference=unchanged, metadata=tested["metadata"]))
    measures = {}
    for group in ("Clean", "OOD", "Light Conditions", "Background Textures", "Sensor Noise"):
        rows = [r for r in results if r["category"] == group or (group=="OOD" and r["suite"] == "plus")]
        if not rows:
            continue
        flips = Counter((r["base"],r["filter"]) for r in rows)
        measures[group] = dict(cases=len(rows), base=sum(r["base"] for r in rows), filter=sum(r["filter"] for r in rows),
                               gains=flips[False,True], losses=flips[True,False],
                               with_any_edits=sum(r["actually_executed_edits"]>0 for r in rows),
                               unchanged_bytes_when_no_edits=sum(not r["actually_executed_edits"] and r["commands_byte_identical_to_reference"] for r in rows),
                               audited_action_chunks=sum(r["audited_action_chunks"] for r in rows))
    output = BASE / f"verified_filter_prefix_{len(results)}.json"
    if results and not output.exists():
        write(output,dict(utc=now(),metrics=measures,results=results,scope="independently accepted shards of the exposed development protocol",
                          protocol=plan["protocol"],sources={**sources,str(ANCHOR):sha(ANCHOR)}))
    print(output, measures, flush=True)


if __name__ == "__main__":
    run()
