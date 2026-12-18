"""Publish the locked wrist depth endpoint and use the original direct evaluator."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from v33.common import ROOT, SHARED, digest, now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v112_fresh_head_evaluation.budget import used_bytes
from v121_adapter_interpolation import evaluation as reference
from v125_plus_glass_replay import production_renderer as renderer
from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
from v166_clean_object_motion_readout.probe import slurm_done
from v216_contact_direct import production as contact
from v216_contact_direct.live_readback import json_lines
from v221_surface_consistency import development as surface
from v224_pose_surface_prior.paired_progress import ANCHOR, IDENTITY, NATIVE, load_proofs
from v227_clean_metric_geometry.depth import read

from .prepare import ARM, BASE, END, OUT as TRAIN, checked


OUT = BASE/"development"
PLAN = OUT/"plan.json"
ASSETS = SHARED/"assets/cosmos_visual_alignment"/BASE.name
COMMON_CAPACITY = contact.room
BASE_SUMMARY = surface.summarize_candidate


def capacity():
    state = COMMON_CAPACITY()
    reservations = {}
    for name in ("v221_surface_consistency","v223_all_reader_surface",
                 "v224_pose_surface_prior","v226_anchored_workspace_attention"):
        path = ASSETS.parent/name
        phases = (("evaluation",EVAL_BYTES),)
        if name.startswith(("v221","v223")):
            phases += (("training",TRAIN_BYTES),)
        reservations[name] = sum(max(0,n-used_bytes(path/k)) for k,n in phases)
    state["other_native_branch_remaining_capacity"] = reservations
    state["projected_bytes"] += sum(reservations.values())
    state["admitted"] = state["admitted"] and state["projected_bytes"]<=state["limit"]
    return state


def freeze(job):
    slurm_done(job)
    p = checked()
    manifest,protocol = reference.checked()
    assert p["cases"]==manifest["case_ids"] and p["protocol"]==protocol["identity_sha256"]
    done = TRAIN/f"GPU_{job}"/"completed.json"
    r = read(done)
    assert r["job"]==job and r["plan"]==p["identity_sha256"] and r["new_updates"]==5000
    assert r["original_clean_only"] and r["no_teacher_in_policy"] and r["shared_writes"]==0
    assert r["coverage"]["unique_episodes"]==308
    trace = done.with_name("updates.jsonl")
    assert sha(trace)==r["updates_sha256"]
    for actual,spec in zip(json_lines(trace),p["schedule"],strict=True):
        assert (actual["step"],actual["key"])==(spec["index"]+1,spec["key"])
        assert (actual["depth"] is None)==(spec["wrist"] is None)
    assert r["point"]["full_restore_exact"] and r["point"]["step"]==END
    assert sha(r["point"]["validation"])==r["point"]["validation_sha256"]
    point = surface.publish(r["point"])
    paths = (done,Path(__file__),BASE/"DEVELOPMENT_GPU.sbatch",reference.MANIFEST,
             renderer.CONTRACT,ROOT/"alignment/cosmos_eval_shard.py")
    plan = dict(utc=now(),cases=p["cases"],protocol=p["protocol"],training_plan=p["identity_sha256"],
                point=point,clean_fixture=manifest["fixtures"]["clean_t00_i07"],
                renderer=renderer.checked(renderer.CONTRACT)["identity_sha256"],
                sources={str(path):sha(path) for path in paths})
    plan["identity_sha256"] = digest(plan)
    write(PLAN,plan)


def summarize(plan):
    BASE_SUMMARY(plan)
    rows,sources = surface.candidate_rows(plan)
    native,native_plan,other_sources = load_proofs(NATIVE)
    old = read(ANCHOR)
    trained = checked()
    assert old["complete_protocol"] and plan["protocol"]==native_plan["protocol"]==old["protocol"]
    assert plan["cases"]==native_plan["cases"]==[r["case_id"] for r in old["rows"]]
    assert native_plan["point"]["receipt"]["sha256"]==trained["control"]["receipt"]["sha256"]
    if len(native)!=len(rows):
        write(OUT/"pair_pending.json",dict(candidate_cases=len(rows),matched_control_cases=len(native),utc=now()))
        return
    pairs = []
    for cand,parent in zip(rows,old["rows"],strict=True):
        control = native[cand["case_id"]]
        assert all(cand[k]==control[k]==parent[k] for k in (*IDENTITY,"perturbation"))
        pairs.append(dict({k:cand[k] for k in IDENTITY},candidate=cand["success"],matched=control["success"],
                          v184=parent["candidate"],candidate_steps=cand["steps"],control_steps=control["steps"]))
    reports = {}
    for comparator in ("matched","v184"):
        report = {}
        for name in ("Clean","OOD","Light Conditions","Background Textures","Sensor Noise"):
            items = [r for r in pairs if r["category"]==name or (name=="OOD" and r["suite"]=="plus")]
            flips = Counter((x[comparator],x["candidate"]) for x in items)
            raw = [dict(x,arm=key,success=x[key]) for x in items for key in (comparator,"candidate")]
            report[name] = dict(cases=len(items),candidate=sum(x["candidate"] for x in items),
                baseline=sum(x[comparator] for x in items), gains=flips[0,1], regressions=flips[1,0],
                task_cluster_95pp=cluster_interval(raw,comparator,"candidate"))
        reports[comparator] = report
    write(OUT/"matched_results.json",dict(utc=now(),protocol=plan["protocol"],one_seed_exposed_development=True,
          metrics=reports,rows=pairs,source_sha256={**sources,**other_sources,str(ANCHOR):sha(ANCHOR)}))


def run(shard, pair_only=False):
    with patch.multiple(surface,BASE=BASE,OUT=OUT,PLAN=PLAN,ARM=ARM,TRAIN=TRAIN,LAST=END,
                        ASSETS=ASSETS,training_plan=checked,freeze=freeze,summarize_candidate=summarize), +         patch.object(contact,"room",capacity):
        if pair_only:
            summarize(read(PLAN))
        else:
            surface.execute(shard)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--shard",type=int,choices=range(7))
    cli.add_argument("--pair",action="store_true")
    args = cli.parse_args()
    run(args.shard,pair_only=args.pair)
