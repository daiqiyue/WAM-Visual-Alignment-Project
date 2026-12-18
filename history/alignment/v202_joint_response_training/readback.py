"""Summarize consecutive verified shards on the original paired cases."""

from collections import defaultdict
from pathlib import Path

from v33.common import ROOT, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v166_clean_object_motion_readout.probe import read


BASE = Path(__file__).resolve().parent / "development"
WRIST = ROOT / "alignment/v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus120.json"


def contrasts(rows, reference):
    wins = [r["case_id"] for r in rows if r["joint_response"] and not r[reference]]
    losses = [r["case_id"] for r in rows if r[reference] and not r["joint_response"]]
    return dict(wins=wins, losses=losses, delta_wins=len(wins)-len(losses))


def summarize(rows):
    return dict(trials=len(rows), successes={name:sum(row[name] for row in rows)
                                           for name in ("joint_response","native","wrist_v184")},
                versus_native=contrasts(rows,"native"), versus_wrist_v184=contrasts(rows,"wrist_v184"))


def run():
    plan = read(BASE / "plan.json")
    assert plan["identity_sha256"] == digest({k:v for k,v in plan.items() if k != "identity_sha256"})
    old = read(WRIST)
    assert old["complete_protocol"] and old["protocol"] == plan["protocol"]
    assert old["checkpoints"]["native"] == plan["control_10k"]
    assert [r["case_id"] for r in old["rows"]] == plan["cases"]
    old_cases = {r["case_id"]:r for r in old["rows"]}
    jobs = read(BASE / "dispatch.json")["jobs"]
    source = {str(WRIST):sha(WRIST), str(BASE / "plan.json"):sha(BASE / "plan.json")}
    rows = []
    for i in range(7):
        path = BASE / f"verified_shard{i}.json"
        if not path.exists():
            break
        verified = read(path)
        assert verified["eval_plan_sha256"] == plan["identity_sha256"]
        assert str(verified["job"]) == str(jobs[str(i)])
        assert observe(str(verified["job"])) == ("COMPLETED", "0:0")
        assert [r["case_id"] for r in verified["rows"]] == plan["cases"][i*20:(i+1)*20]
        for new in verified["rows"]:
            previous = old_cases[new["case_id"]]
            assert new["checkpoint_sha256"] == plan["point"]["receipt"]["sha256"]
            assert all(new[k] == previous[k] for k in ("task_index","category","suite","perturbation",
                                                       "init_state_id","policy_seed","protocol_sha256"))
            assert new["success"] in (0,1)
            assert sha(new["metadata"]) == new["metadata_sha256"]
            rows.append(dict(case_id=new["case_id"],suite=new["suite"],category=new["category"],
                             joint_response=new["success"],native=previous["native"],wrist_v184=previous["candidate"],
                             video=new["video"],metadata=new["metadata"]))
        source[str(path)] = sha(path)
    assert len(rows) >= 20
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)
        if row["suite"] == "plus":
            groups["Plus"].append(row)
    count = len(rows)-20
    result = dict(utc=now(),scope="consecutive fixed exposed development cases",full_protocol=count==120,
                  protocol=plan["protocol"], metrics={k:summarize(v) for k,v in groups.items()},
                  source_sha256=source, rows=rows)
    output = BASE / f"paired_verified_prefix_plus{count}.json"
    if output.exists():
        old = read(output)
        assert {k:v for k,v in old.items() if k!="utc"} == {k:v for k,v in result.items() if k!="utc"}
    else:
        write(output,result)
    print(output)
    print(result["metrics"])


if __name__ == "__main__":
    run()
