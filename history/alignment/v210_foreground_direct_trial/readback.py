"""Independently compare verified foreground rollouts to both fixed 10k references."""

from collections import defaultdict
from pathlib import Path

from v33.common import ROOT, digest, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v166_clean_object_motion_readout.probe import read


DEVELOPMENT = Path(__file__).resolve().parent / "development"
REFERENCES = ROOT / "alignment/v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus120.json"
ARMS = ("foreground", "native", "wrist_v184")
CASE_FIELDS = ("task_index", "category", "suite", "perturbation", "init_state_id",
               "policy_seed", "protocol_sha256")


def exact_start(directory):
    guard = read(directory / "canonical_start_guard.json")
    canonical = read(Path(guard["canonical"]))
    assert guard["passed"] and all(canonical[key] == value for key, value in guard["actual"].items()), directory
    reset = read(directory / "reset.json")
    assert all(reset[key] == 0 for key in ("counter", "action_chunk_index", "reference_cache_entries_after"))
    return guard["actual"], reset["RNG_seed"]


def summarize(rows):
    result = {"cases": len(rows), "successes": {arm: sum(row[arm] for row in rows) for arm in ARMS}}
    for reference in ARMS[1:]:
        result[f"against_{reference}"] = {
            "gains": [row["case_id"] for row in rows if row["foreground"] > row[reference]],
            "losses": [row["case_id"] for row in rows if row["foreground"] < row[reference]],
        }
    return result


def run():
    plan_path = DEVELOPMENT / "plan.json"
    plan = read(plan_path)
    assert plan["identity_sha256"] == digest({key: val for key, val in plan.items() if key != "identity_sha256"})
    reference = read(REFERENCES)
    assert reference["complete_protocol"] and reference["protocol"] == plan["protocol"]
    assert reference["checkpoints"]["native"] == plan["control_10k"]
    assert [row["case_id"] for row in reference["rows"]] == plan["cases"]
    old = {row["case_id"]: row for row in reference["rows"]}
    dispatch = read(DEVELOPMENT / "dispatch.json")["jobs"]
    sources = {str(path): sha(path) for path in (REFERENCES, plan_path)}
    groups = defaultdict(list)
    all_rows = []
    for shard in range(7):
        path = DEVELOPMENT / f"verified_shard{shard}.json"
        if not path.exists():
            break
        report = read(path)
        assert report["eval_plan_sha256"] == plan["identity_sha256"]
        assert report["job"] == dispatch[str(shard)] and observe(report["job"]) == ("COMPLETED", "0:0")
        assert [row["case_id"] for row in report["rows"]] == plan["cases"][20 * shard:20 * (shard + 1)]
        sources[str(path)] = sha(path)
        for row in report["rows"]:
            case = row["case_id"]
            past = old[case]
            assert all(row[key] == past[key] for key in CASE_FIELDS), case
            assert row["checkpoint_sha256"] == plan["point"]["receipt"]["sha256"]
            meta = Path(row["metadata"])
            assert sha(meta) == row["metadata_sha256"]
            first = exact_start(meta.parent)
            assert first[1] == row["policy_seed"]
            assert all(first == exact_start(Path(past[f"{arm}_video"]).parent)
                       for arm in ("native", "candidate")), case
            paired = dict(case_id=case, category=row["category"], suite=row["suite"], job=report["job"],
                          foreground=row["success"], native=past["native"], wrist_v184=past["candidate"],
                          foreground_steps=row["steps"], native_steps=past["native_steps"],
                          wrist_steps=past["candidate_steps"], foreground_video=row["video"],
                          native_video=past["native_video"], wrist_video=past["candidate_video"])
            groups[row["category"]].append(paired)
            if row["suite"] == "plus":
                groups["Plus"].append(paired)
            all_rows.append(paired)
    assert groups["Clean"] and len(groups["Clean"]) == 20
    plus = len(groups["Plus"])
    output = DEVELOPMENT / f"paired_verified_prefix_plus{plus}.json"
    result = dict(scope="consecutive exposed development cases", full_protocol=plus == 120,
                  plan=plan["identity_sha256"], sources=sources, rows=all_rows,
                  metrics={key: summarize(rows) for key, rows in groups.items()})
    if output.exists():
        assert read(output) == result
    else:
        write(output, result)
    print(output, result["metrics"], flush=True)


if __name__ == "__main__":
    run()
