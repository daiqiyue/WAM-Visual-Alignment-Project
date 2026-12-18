"""Independently compare completed development trials with identical case identities."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from v375_current_spatial_envelope import readback


BASE = Path(__file__).resolve().parent
BRANCHES = {
    "all_eight": (BASE.parent / "v380_multiband_state_memory", "multiband_state_memory"),
    "early_four": (BASE / "early_four", "early_four"),
    "late_four": (BASE / "late_four", "late_four"),
}


def completed(key, scratch):
    root, arm = BRANCHES[key]
    out = root / "development"
    if not (out / arm / "budget.json").is_file():
        return None
    target = Path(scratch) / f"{key}.json"
    with patch.multiple(readback, BASE=root, OUT=out, ARM=arm):
        readback.snapshot(target)
    snapshot = readback.read(target)
    plan = readback.read(out / arm / "plan.json")
    return snapshot, plan


def paired(ref, candidate, lookup):
    case_data = [(case, ref[case], candidate[case]) for case in sorted(ref.keys() & candidate.keys())]
    groups = defaultdict(list)
    for case, baseline, variant in case_data:
        category = lookup[case]["category"]
        groups[category].append((case, baseline, variant))
        if category != "Clean":
            groups["Plus"].append((case, baseline, variant))
    result = {}
    for category, rows in groups.items():
        gains = [c for c,r,a in rows if a and not r]
        losses = [c for c,r,a in rows if r and not a]
        task = defaultdict(list)
        for case,r,a in rows:
            task[lookup[case]["task"]].append(int(a)-int(r))
        values = np.array([np.mean(v) for v in task.values()])
        rng = np.random.default_rng(381)
        draws = rng.integers(0,len(values),size=(10000,len(values)))
        result[category] = dict(cases=len(rows), reference_success=sum(r for _,r,_ in rows),
                                candidate_success=sum(a for _,_,a in rows), gains=gains, losses=losses,
                                net_percentage_points=100*(len(gains)-len(losses))/len(rows),
                                task_equal_descriptive_95pp=np.quantile(100*values[draws].mean(1),[.025,.975]).tolist())
    return result


def run(target, require_complete):
    proof, plans, lookup = {}, {}, {}
    indexed = {"v184":{}}
    with TemporaryDirectory(prefix="libero_readers_audit_",dir="/tmp") as scratch:
        for key in BRANCHES:
            p = completed(key,scratch)
            if p is None:
                continue
            snapshot, plan = p
            proof[key] = snapshot
            plans[key] = plan
            indexed[key] = {}
            for row in snapshot["rows"]:
                case = row["case"]
                known = dict(category=row["category"],task=row["task"])
                assert lookup.setdefault(case,known) == known
                expected, observed = row["anchor_success"],row["success"]
                assert indexed["v184"].setdefault(case,expected) == expected
                indexed[key][case] = observed
    if plans:
        common = next(iter(plans.values()))
        assert all(p[key]==common[key] for p in plans.values() for key in ("atlas_sha256","cases","protocol"))
    complete = all(key in proof and proof[key]["complete_development"] for key in BRANCHES)
    if require_complete:
        assert complete
    contrasts = [("v184",k) for k in BRANCHES]
    contrasts += [("early_four","late_four"),("all_eight","late_four"),("all_eight","early_four")]
    comparisons = {f"{a}_vs_{b}": paired(indexed[a],indexed[b],lookup) for a,b in contrasts if a in indexed and b in indexed}
    with target.open("x") as handle:
        json.dump(dict(scope="fixed development; each comparison uses its actual common cases",
                       complete=complete, completed={k:len(v) for k,v in indexed.items()},
                       plan_identities={k:p["identity_sha256"] for k,p in plans.items()},comparisons=comparisons,
                       rows={k:v["rows"] for k,v in proof.items()}),handle,indent=2)
        handle.write("\n")
    print({k:{cat:(v["candidate_success"],v["reference_success"],v["cases"])
             for cat,v in stat.items()} for k,stat in comparisons.items()},flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--complete",action="store_true")
    a = p.parse_args()
    run(a.output,a.complete)
