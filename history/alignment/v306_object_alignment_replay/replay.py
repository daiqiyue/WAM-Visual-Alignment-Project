"""Localize outcome changes using existing commands from completed paired policies."""
from collections import Counter
import os
from pathlib import Path
import sys

from v33.common import ROOT, digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v224_pose_surface_prior.paired_progress import IDENTITY, NATIVE, load_proofs
from v227_clean_metric_geometry.depth import read
from v291_refresh_failure_physics import replay as archived
from v291_refresh_failure_physics.goal_readback import trace as goal_trace
from v121_adapter_interpolation import evaluation as reference

BASE = Path(__file__).resolve().parent
CANDIDATE = ROOT/"alignment/v282_placement_policy/development"
PLAN = BASE/"plan.json"
ARMS = ("native_15k", "placement_alignment_15k")


def lock():
    assert observe("7229750") == ("COMPLETED", "0:0")
    manifest, protocol = reference.checked()
    native, native_plan, baseline_files = load_proofs(NATIVE)
    alignment, arm_plan, alignment_files = load_proofs(CANDIDATE)
    assert set(native) == set(alignment) == set(manifest["case_ids"])
    assert len(native) == 140 and native_plan["protocol"] == arm_plan["protocol"] == protocol["identity_sha256"]
    all_cases = {r["case_id"]:r for r in protocol["cases"]}
    target_plan = archived.target_anchor.PLAN
    targets = read(target_plan)["cases"]
    files = (Path(__file__), BASE/"CPU.sbatch", Path(archived.__file__), Path(sys.modules[goal_trace.__module__].__file__),
             reference.MANIFEST, target_plan, NATIVE/"plan.json", CANDIDATE/"plan.json",
             Path(sys.modules[archived.Trace.__module__].__file__))
    hashes = {**baseline_files, **alignment_files, **{str(p):sha(p) for p in files}}
    cases = []
    for cid in manifest["case_ids"]:
        old, new, case = native[cid],alignment[cid],all_cases[cid]
        assert all(old[key] == new[key] for key in IDENTITY)
        if old["success"] == new["success"] or old["suite"] != "plus":
            continue
        t,i = case["task_index"],case["spec"]["init_state_id"]
        target = targets[f"clean_t{t:02d}_i{i:02d}"]["target"]
        path = archived.VENDOR/"libero/libero"
        name = case["spec"]["base_task_name"]
        bddl = path/"bddl_files/libero_10"/f"{name}.bddl"
        init = path/"init_files/libero_10"/f"{name}.pruned_init"
        evidence = [bddl,init,Path(case["canonical_start_reference"])]
        records = {}
        for arm,row in zip(ARMS,(old,new),strict=True):
            meta = Path(row["metadata"])
            assert sha(meta) == row["metadata_sha256"]
            records[arm] = archived.artifact(meta.parent,bool(row["success"]),row["steps"],
                                              row["executed_action_array_sha256"],case)
            evidence.extend(meta.parent/f for f in ("metadata.json","actions.npy","initial_sim_state.npy",
                                                     "raw_initial_state_guard.json","canonical_start_guard.json"))
        hashes.update({str(p):sha(p) for p in evidence})
        cases.append(dict(case=case,target=target,bddl=str(bddl),initial=str(init),records=records))
    p = dict(utc=now(), source_completed_cases=140, all_outcome_discordant_plus_cases=True,
             only_archived_actions=True, no_gpu=True, new_scored_rollouts=0, cases=cases, source_sha256=hashes)
    p["identity_sha256"] = digest(p)
    write(PLAN,p)


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k != "identity_sha256"})
    assert all(sha(f) == h for f,h in p["source_sha256"].items())
    return p


def run():
    from simulator_logging import prepare_simulator_logging

    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    if not PLAN.exists():
        lock()
    p = checked()
    out = BASE/f"CPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT/"phase1/configs/libero")
    sys.path.insert(0,str(archived.VENDOR))
    prepare_simulator_logging(out)
    rows, counts = [], {arm:Counter() for arm in ARMS}
    for entry in p["cases"]:
        case = entry["case"]
        cid, target = case["case_id"],entry["target"]
        effects = {}
        for arm,record in entry["records"].items():
            dest = out/f"{cid}_{arm}.json"
            result = archived.simulate(entry,record,dest)
            event = dict(result,trace=str(dest),sha256=sha(dest),action_sha256=record["action_sha256"])
            effect = goal_trace(event,target)
            assert effect["all_at_stop"] == record["score"]
            effects[arm] = dict(event=event,goal=effect,success=record["score"])
            if not record["score"]:
                report = counts[arm]
                report["regressions"] += 1
                report["target_contact"] += event["first_contact"] is not None
                report["stable_bilateral"] += event["sustained_bilateral"] is not None
                report["moved_2cm"] += event["moved_2cm"] is not None
                report["stable_and_moved"] += event["sustained_bilateral"] is not None and event["moved_2cm"] is not None
                report["target_predicate_reached"] += effect["target_goal_ever"] is True
                report["target_predicate_available"] += effect["target_goal_ever"] is not None
        rows.append(dict(case_id=cid,category=case["category"],target=target,arms=effects))
        print("REPLAYED",cid,[(arm,e["success"],e["event"]["moved_2cm"],e["goal"]["target_goal_ever"])
                              for arm,e in effects.items()],flush=True)
    assert len({row["case_id"] for row in rows}) == len(p["cases"])
    write(BASE/"verified.json",dict(utc=now(),plan=p["identity_sha256"], job=os.environ["SLURM_JOB_ID"],
          total_pairs=len(rows), exact_recorded_outcome_all=True, new_policy_rollouts=0,
          new_updates=0, failed_arm_counts=counts, rows=rows))


if __name__ == "__main__":
    run()
