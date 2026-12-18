"""Lock or summarize the full exposed continuation cohort after independent integration."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import csv
from random import Random

import numpy as np

from continue_native import HERE, ORIGINS, filehash, read, write
from verify_continuation import read_arm

SHARDS = 8
SMOKE_LOCK = HERE/"continuation_smoke_retry_lock.json"
MAIN_ORDER = ("live_delayed","live_immediate","prior_immediate","original_immediate")


def freeze(smoke_output):
    smoke_output = smoke_output.resolve()
    smoke = read(smoke_output)
    assert smoke["plan_sha256"]==filehash(SMOKE_LOCK)
    assert smoke["matched_handoff_and_first_shadow"]==smoke["total"]==2
    assert smoke["training_updates"]==smoke["reserved_cases_opened"]==0
    witnesses = read(HERE/"anchor_panel_verified.json")
    assert witnesses["complete"] and witnesses["verified"]==50 and witnesses["scope_cases"]==56
    panel = read(HERE/"anchor_panel_lock.json")
    prior = read(HERE/"lock.json")
    registry = panel["registered"]
    source = {r["case"]["case_id"]:r for group in prior["cases"] for r in group}
    current = read(SMOKE_LOCK)
    already = {r["case"] for r in smoke["results"]}
    assert already==set(current["cases"]) and already<=set(witnesses["witnesses"])
    assert set(panel["unobserved"])==set(witnesses["untouched"])
    assert set(registry)==set(witnesses["witnesses"])|set(witnesses["untouched"])
    assert set(registry).isdisjoint({c for c,v in source.items() if v["case"]["category"]=="Language Instructions"})
    cases = {}
    for cid,entry in witnesses["witnesses"].items():
        r = registry[cid]
        assert r["raw_start"]==entry["raw_start"]
        assert all(entry["arms"][a]["restart_prefix_sha256"]==b["restart_prefix_sha256"]
                   for a,b in r["anchors"].items())
        for a,b in r["anchors"].items():
            assert entry["arms"][a]["restart_commands"]==b["restart_commands"]
        cases[cid] = dict(item=source[cid],witness=entry["arms"],registry=r)
    order = sorted(set(cases)-already,key=lambda cid:(registry[cid]["category"],registry[cid]["task"],cid))
    groups = [order[slot::SHARDS] for slot in range(SHARDS)]
    assert all(len(group)==6 for group in groups)
    new_sources = [Path(__file__),HERE/"continuation_panel_gpu.sbatch",HERE/"anchor_panel_lock.json",
                   HERE/"anchor_panel_verified.json",SMOKE_LOCK,smoke_output,
                   *(HERE/registry[c]["witness_source"] for c in order)]
    hashes = dict(current["sources"])
    hashes.update({str(p):filehash(p) for p in new_sources})
    for path,checksum in hashes.items():
        assert filehash(Path(path))==checksum
    roster = {c:dict(category=r["category"],task=r["task"],raw_start=r["raw_start"]) for c,r in registry.items()}
    category_counts = Counter(r["category"] for r in roster.values())
    assert category_counts["Clean"]==8 and len(category_counts)==7 and set(category_counts.values())=={8}
    output = HERE/"native_panel"
    output.mkdir()
    overall = dict(
        groups=groups,smoke_done=sorted(already),smoke_output=str(smoke_output),
        smoke_sha256=filehash(smoke_output),roster=roster,untouched=witnesses["untouched"],
        untreated_outcomes={c:source[c]["ref_success"] for c in witnesses["untouched"]},
        conditions=list(MAIN_ORDER),sources=hashes,full_plan_cases=56,measurement_scope="exposed development",
        protected_cases_read=0,training_updates=0,
    )
    write(output/"execution.json",overall)
    for n,group in enumerate(groups):
        write(output/f"slot_{n}.json",dict(
            **{k:current[k] for k in ("checkpoint","point","training_plan","archive_sha256",
                                      "conditions","max_steps","inaccessible_panel_opened","training_updates")},
            cases={c:cases[c] for c in group},sources=hashes,
            scope=f"exposed development fixed denominator, slot {n}",
        ))
    print("Fixed cohort",len(roster),"smoke reuse",len(already),"untouched",len(witnesses["untouched"]),"fresh GPU",len(order))


def records(protocol,jobs):
    measurements = {}
    for job in jobs:
        folder = HERE/f"continue_GPU_{job}"
        record = read(folder/"verified.json")
        expected = [HERE/"native_panel"/f"slot_{i}.json" for i in range(len(protocol["groups"]))]
        local, = [p for p in expected if filehash(p)==record["plan_sha256"]]
        manifest = read(local)
        assert record["training_updates"]==record["protected_cases_read"]==0
        assert record["cases"]==len(manifest["cases"])
        assert record["verified_live_handoff_packet_matches"]==len(manifest["cases"])
        rows = {(r["case"],r["condition"]):r for r in record["rows"]}
        assert set(rows)=={(c,a) for c in manifest["cases"] for a,_ in ORIGINS}
        for cid,item in manifest["cases"].items():
            assert cid not in measurements
            controls = {}
            for name,branch in ORIGINS:
                r = rows[cid,name]
                read_arm(folder,item,name,branch,r)
                controls[name]=r
            for field in ("first_packet_sha256","handoff_observation_sha256","handoff_physics_sha256"):
                assert controls["live_delayed"][field] == controls["live_immediate"][field]
            measurements[cid] = dict(cases=controls, source=folder.name)
    return measurements


def contrasts(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["task"],row["category"]=="Objects Layout"),{}).setdefault(row["raw_start"],[]).append(row)
    stats = {}
    for other in ("live_delayed","prior_immediate","original_immediate"):
        deltas = []
        paired = [(r["arms"]["live_immediate"]["success"],r["arms"][other]["success"]) for r in rows]
        rng = Random(20261213)
        for _ in range(10000):
            sample = [row for g in groups.values() for cluster in rng.choices(list(g.values()),k=len(g)) for row in cluster]
            deltas.append(100*np.mean([int(r["arms"]["live_immediate"]["success"])-int(r["arms"][other]["success"]) for r in sample]))
        stats[other] = dict(paired_gain=sum(a and not b for a,b in paired),
                            paired_loss=sum(b and not a for a,b in paired),
                            net_pp=100*float(np.mean([int(a)-int(b) for a,b in paired])),
                            descriptive_interval_pp=np.quantile(deltas,[.025,.975]).tolist())
    return stats


def finalize(jobs,output):
    execution = read(HERE/"native_panel/execution.json")
    new = records(execution,jobs)
    smoke = read(Path(execution["smoke_output"]))
    assert filehash(Path(execution["smoke_output"]))==execution["smoke_sha256"]
    assert not set(new)&set(execution["smoke_done"])
    for row in smoke["results"]:
        cid = row["case"]
        new[cid] = dict(cases=row["outcomes"],source=f"integration_{smoke['job']}")
    assert set(new)|set(execution["untouched"]) == set(execution["roster"])
    witness = read(HERE/"anchor_panel_verified.json")["witnesses"]
    rows = []
    for cid,labels in execution["roster"].items():
        if cid in new:
            used = new[cid]["cases"]
        else:
            success = execution["untreated_outcomes"][cid]
            used = {a:dict(success=success,terminal_mug=None,terminal_other=None,steps=None,
                           detached_mug_last_8=None) for a in MAIN_ORDER}
        handoff = witness.get(cid)
        rows.append(dict(**labels,case=cid,
                         live_mug_stable_at_handoff=handoff["arms"]["live_goal"]["stable_detached"] if handoff else None,
                         arms={name:{key:used[name][key] for key in (
            "success","terminal_mug","terminal_other","steps","detached_mug_last_8")} for name in MAIN_ORDER},
            source=new.get(cid,{}).get("source","unchanged_unobserved")))
    groups = {"primary":[r for r in rows if r["category"]!="Clean"],"clean":[r for r in rows if r["category"]=="Clean"]}
    info = {}
    for label,items in groups.items():
        info[label] = dict(n=len(items), triggered=sum(r["source"]!="unchanged_unobserved" for r in items),
                           success={a:sum(r["arms"][a]["success"] for r in items) for a in MAIN_ORDER})
        if label=="primary":
            info[label]["paired"] = contrasts(items)
        observed = [r for r in items if r["live_mug_stable_at_handoff"] is not None]
        info[label]["observable_terminal"] = {
            a:dict(n=len(observed),first_complete=sum(r["arms"][a]["terminal_mug"] for r in observed),
                   other_complete=sum(r["arms"][a]["terminal_other"] for r in observed)) for a in MAIN_ORDER
        }
        begun_with_mug = [r for r in observed if r["live_mug_stable_at_handoff"]]
        info[label]["same_live_prefix_with_stable_mug"] = {
            a:dict(n=len(begun_with_mug),mug_retained=sum(r["arms"][a]["terminal_mug"] for r in begun_with_mug),
                   full_task=sum(r["arms"][a]["success"] for r in begun_with_mug))
            for a in ("live_delayed","live_immediate")
        }
    write(output,dict(scopes=info,rows=rows,training_updates=0,protected_cases_read=0))
    with output.with_suffix(".csv").open("x",newline="") as f:
        data = [dict(case=row["case"],task=row["task"],raw_start=row["raw_start"],category=row["category"],
                     **{f"{a}.{k}":v for a,b in row["arms"].items() for k,v in b.items()})
                for row in rows]
        w = csv.DictWriter(f,fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)
    print(info)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--freeze",type=Path)
    parser.add_argument("--jobs",type=int,nargs="+")
    parser.add_argument("--out",type=Path)
    a=parser.parse_args()
    if a.freeze:
        freeze(a.freeze)
    else:
        finalize(a.jobs,a.out)
