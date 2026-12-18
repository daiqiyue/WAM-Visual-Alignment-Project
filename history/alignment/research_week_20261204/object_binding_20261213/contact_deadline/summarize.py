"""Verify and tabulate the delivery-window comparison without rereading scores for selection."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from math import dist, isclose
from pathlib import Path
from statistics import mean
from random import Random
import csv
import json

HERE = Path(__file__).resolve().parent
CONDITIONS = ("original","clean_goal","live_goal")
METRICS = ("success","target_terminal","stable_detached")


def read(path):
    return json.loads(path.read_bytes())


def count(values):
    return {"true":sum(v is True for v in values),
            "false":sum(v is False for v in values),
            "unobserved":sum(v is None for v in values)}


def check_commands(row, plan):
    arms = row["arms"]
    original = arms["original"]
    opportunity = original["opportunity"]
    spec = plan["targets"][str(row["task"])]
    assert tuple(arms) == CONDITIONS and original["changed_commands"] == 0
    expected_total = original["steps"]
    for name in CONDITIONS:
        a = arms[name]
        assert a["opportunity"] == opportunity and a["source_commands_available"] == expected_total
        assert a["steps"] <= expected_total and a["steps"] <= 520
        if opportunity is None:
            assert dict(a,reused=False) == original
            continue
        assert a["reused"] is False and 1 <= opportunity["opening"]-opportunity["trigger"] <= 12
        assert opportunity["observation"]["contact"] == 3
        assert a["changed_commands"] <= len(a["correction"]) <= 12
        assert (a["at_open"] is None) == (a["steps"] < opportunity["opening"]+1)
        if a["at_open"]:
            observed = a["at_open"]
            error = dist([a+b for a,b in zip(observed["plate"][:2],spec["mug_offset"][:2])],observed["mug"][:2])
            assert isclose(error*100,observed["true_error_cm"],abs_tol=1e-10)
        for entry in a["correction"]:
            observation = entry["observation"]
            assert opportunity["trigger"] <= observation["step"] < opportunity["opening"]
            goal = spec["plate"][:2] if name=="clean_goal" else observation["plate"][:2]
            signed = [5*(p+o-x) for p,o,x in zip(goal,spec["mug_offset"][:2],observation["mug"][:2])]
            scale = min(1,.4/max(dist(signed,[0,0]),1e-10))
            requested = [scale*v for v in signed]
            assert all(isclose(a,b,abs_tol=1e-10) for a,b in zip(requested,entry["requested"]))
            expected = [min(1,max(-1,a+b)) for a,b in zip(entry["old_xy"],requested)]
            assert all(isclose(a,b,abs_tol=1e-7) for a,b in zip(expected,entry["new_xy"]))


def flip(rows, comparator, metric):
    better = [r for r in rows if r["arms"][comparator][metric] is False and r["arms"]["live_goal"][metric] is True]
    worse = [r for r in rows if r["arms"][comparator][metric] is True and r["arms"]["live_goal"][metric] is False]
    return dict(gains=[r["case"] for r in better],losses=[r["case"] for r in worse],
                gain_starts=sorted({r["raw_start"] for r in better}),
                loss_starts=sorted({r["raw_start"] for r in worse}))


def extract_summary(rows):
    comparisons = {a:{m:flip(rows,a,m) for m in METRICS} for a in CONDITIONS[:2]}
    active = [r for r in rows if r["arms"]["original"]["opportunity"] is not None]
    return dict(cases=len(rows), raw_starts=len({r["raw_start"] for r in rows}), triggered=len(active),
                triggered_raw_starts=len({r["raw_start"] for r in active}),
                columns={a:{m:count([r["arms"][a][m] for r in rows]) for m in METRICS}
                         for a in CONDITIONS},
                comparison=comparisons,
                changed={a:sum(r["arms"][a]["changed_commands"]>0 for r in active) for a in CONDITIONS},
                early_exits={a:Counter(r["arms"][a]["reason"] for r in active
                                      if r["arms"][a]["steps"]<r["arms"][a]["source_commands_available"])
                             for a in CONDITIONS},
                mean_triggered_xy_cm={a:mean(r["arms"][a]["at_open"]["true_error_cm"] for r in active)
                                      if active and all(r["arms"][a]["at_open"] for r in active) else None
                                      for a in CONDITIONS})


def primary_cluster_intervals(rows):
    """Condition on the two tasks and preserve the original layout category weight."""
    strata = defaultdict(lambda:defaultdict(list))
    for r in rows:
        stratum = (r["task"],r["category"] == "Objects Layout")
        strata[stratum][r["raw_start"]].append(r)
    assert len(strata) == 4 and all(len(cluster) == 4 for cluster in strata.values())
    comparisons = {}
    for arm in CONDITIONS[:2]:
        estimates = {}
        for metric in METRICS:
            by_stratum = []
            for clusters in strata.values():
                counts = []
                for cases in clusters.values():
                    paired = [(r["arms"][arm][metric],r["arms"]["live_goal"][metric]) for r in cases]
                    differences = [int(b)-int(a) for a,b in paired if a is not None and b is not None]
                    counts.append((sum(differences),len(differences)))
                by_stratum.append(counts)
            rng = Random(20261213)
            values = []
            for _ in range(10000):
                draw = [entry for counts in by_stratum for entry in rng.choices(counts,k=len(counts))]
                denom = sum(n for _,n in draw)
                if denom:
                    values.append(100*sum(diff for diff,_ in draw)/denom)
            values.sort()
            numerator = sum(diff for groups in by_stratum for diff,_ in groups)
            denominator = sum(n for groups in by_stratum for _,n in groups)
            interval = ([values[round((len(values)-1)*q)] for q in (.025,.975)] if values else None)
            estimates[metric] = dict(paired_n=denominator,
                                      net_pp=100*numerator/denominator if denominator else None,
                                      descriptive_95_pp=interval)
        comparisons[f"live_goal_minus_{arm}"] = estimates
    return dict(method="16 raw starts resampled within fixed task and layout strata",
                metrics=comparisons)


def report(jobs, out, partial):
    plan_path = HERE/"lock.json"
    plan = read(plan_path)
    plan_hash = sha256(plan_path.read_bytes()).hexdigest()
    rows = []
    observed = []
    for slot,items in enumerate(plan["cases"]):
        matches = [HERE/f"result-{job}_{slot}.json" for job in jobs]
        matches = [x for x in matches if x.is_file()]
        if not matches:
            assert partial, (slot,"missing")
            continue
        assert len(matches) == 1, (slot,matches)
        result = read(matches[0])
        assert result["slot"] == slot and result["lock"] == plan_hash
        assert len(result["rows"]) == len(items)
        for r,item in zip(result["rows"],items):
            c = item["case"]
            assert (r["case"],r["raw_start"],r["task"],r["category"],r["archive"]) == (
                c["case_id"],c["raw_float64_sha256"],c["task_index"],c["category"],item["member"])
            assert r["arms"]["original"]["success"] == item["ref_success"]
            check_commands(r,plan)
            rows.append(r)
        observed.append(dict(slot=slot,archive=matches[0].name,sha256=sha256(matches[0].read_bytes()).hexdigest()))
    assert rows and len({r["case"] for r in rows}) == len(rows)
    partition = {
        "primary":[r for r in rows if r["category"] not in ("Clean","Language Instructions")],
        "clean":[r for r in rows if r["category"]=="Clean"],
        "language":[r for r in rows if r["category"]=="Language Instructions"],
    }
    scopes = {group:extract_summary(rs) for group,rs in partition.items()}
    categories = {c:extract_summary([r for r in rows if r["category"]==c])
                  for c in sorted({r["category"] for r in rows})}
    verified_all = len(rows) == plan["all_starts"]
    passed = None
    if verified_all:
        assert {g:scopes[g]["cases"] for g in scopes} == plan["scopes"]
        primary = scopes["primary"]["comparison"]
        jointly_rescued = set(primary["original"]["success"]["gains"]) & set(primary["clean_goal"]["success"]["gains"])
        starts = {r["raw_start"] for r in partition["primary"] if r["case"] in jointly_rescued}
        passed = len(starts)>=2 and all(not p["success"]["losses"] and not p["stable_detached"]["losses"]
                                       for p in primary.values())
    output = dict(verified_all=verified_all,gate_passed=passed,locked_cases=plan["all_starts"],
                  verified_cases=len(rows),assessments=scopes,by_category=categories,segments=observed,
                  paired_intervals=primary_cluster_intervals(partition["primary"]) if verified_all else None,
                  learned_policy_scores=0,plus_training_inputs=0,protected_cases_read=0)
    with out.open("x") as f:
        json.dump(output,f,indent=2,allow_nan=False)
    if verified_all:
        with (HERE/"per_case.csv").open("x",newline="") as f:
            records = []
            for r in rows:
                entry = {k:r[k] for k in ("case","task","category","raw_start","archive")}
                base = r["arms"]["original"]
                entry.update(trigger=None if not base["opportunity"] else base["opportunity"]["trigger"],
                             opening=None if not base["opportunity"] else base["opportunity"]["opening"])
                for name,a in r["arms"].items():
                    for key in (*METRICS,"steps","changed_commands","reason","reused"):
                        entry[f"{name}.{key}"] = a[key]
                    entry[f"{name}.xy_error_at_open_cm"] = a["at_open"]["true_error_cm"] if a["at_open"] else None
                records.append(entry)
            table = csv.DictWriter(f,fieldnames=records[0].keys())
            table.writeheader()
            table.writerows(records)
    for key,value in scopes.items():
        print(key,value["cases"],value["raw_starts"],value["triggered"],value["columns"])
    print("Gate",passed)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--jobs",type=int,nargs="+",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--partial",action="store_true")
    a = parser.parse_args()
    report(a.jobs,a.out,a.partial)
