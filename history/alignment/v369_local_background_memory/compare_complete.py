"""Combine independently verified dev rollouts from fixed native-checkpoint arms."""

import csv
from pathlib import Path

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v367_clean_static_background import readback


BASE = Path(__file__).resolve().parent
ARMS = {
    "local": (BASE, "local_background_memory", "7238471"),
    "robust": (BASE.parent/"v368_clean_robust_background", "robust_background", "7238289"),
    "strict": (BASE.parent/"v367_clean_static_background", "static_background", "7237958"),
}


def complete(name, folder, arm, controller):
    slurm_done(controller)
    dispatch = read(folder/"development/dispatch.json")
    jobs = dispatch["arms"][arm]["jobs"]
    assert set(jobs) == set(map(str,range(7)))
    for job in jobs.values():
        slurm_done(job)
    target = BASE/f"complete_readback_{name}_20261122.json"
    if not target.exists():
        readback.BASE, readback.OUT, readback.ARM = folder, folder/"development", arm
        readback.readback(target)
    d = read(target)
    assert d["complete_development"] and len(d["rows"])==140
    return target, d["rows"]


def main():
    dest = BASE/"complete_four_way_20261122.json"
    csv_path = BASE/"complete_four_way_20261122.csv"
    assert not dest.exists() and not csv_path.exists()
    tables, files = {}, {}
    for name, (folder, arm, controller) in ARMS.items():
        p, x = complete(name,folder,arm,controller)
        tables[name] = {r["case"]: r for r in x}
        files[str(p)] = sha(p)
    assert all(list(a)==list(tables["local"]) for a in tables.values())
    rows = []
    for case, a in tables["local"].items():
        assert all((x[case]["category"], x[case]["task"], x[case]["reference_success"]) ==
                   (a["category"], a["task"], a["reference_success"]) for x in tables.values())
        rows.append(dict(case_id=case,task_index=a["task"],category=a["category"],v184=int(a["reference_success"]),
                         **{k:int(x[case]["success"]) for k,x in tables.items()}))
    categories = {"Clean":20,"Plus":120,"Light Conditions":40,"Background Textures":40,"Sensor Noise":40}
    stats = {}
    for name, count in categories.items():
        group = [r for r in rows if r["category"]==name or (name=="Plus" and r["category"]!="Clean")]
        assert len(group)==count
        rates = {k:sum(r[k] for r in group) for k in ("v184",*ARMS)}
        contrasts = {}
        for left,right in (("v184","local"),("v184","robust"),("v184","strict"),("robust","local")):
            stack = [dict(r, arm=k, success=r[k]) for k in (left,right) for r in group]
            gains = [r["case_id"] for r in group if not r[left] and r[right]]
            losses = [r["case_id"] for r in group if r[left] and not r[right]]
            contrasts[f"{right}_vs_{left}"] = dict(gains=gains,losses=losses,
                net_pp=100*(len(gains)-len(losses))/len(group),
                task_interval_pp=cluster_interval(stack,left,right))
        stats[name] = dict(trials=count,successes=rates,paired=contrasts)
    with csv_path.open("x",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(dest,dict(utc=now(),scope="fixed exposed single-seed development subset",
         models_frozen=True,no_new_optimizer_updates=True,paired_all_cases=len(rows),
         metrics=stats,sources=files,csv_sha256=sha(csv_path),rows=rows))
    print({k:v["successes"] for k,v in stats.items()},flush=True)


if __name__=="__main__":
    main()
