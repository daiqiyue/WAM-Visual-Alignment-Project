"""Extend the fixed mechanical readback to every completed Plus outcome flip."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read

from . import replay as run


def complete(scoring_job):
    from simulator_logging import prepare_simulator_logging

    slurm_done(scoring_job)
    slurm_done((run.BASE/"submission.txt").read_text().splitlines()[-1])
    previous=run.checked()
    old_path=run.BASE/"verified.json"
    scores_path=run.refresh.OUT/"verified.json"
    old, scores=read(old_path),read(scores_path)
    assert previous["identity_sha256"]==old["plan"] and scores["new_score_count"]==140
    locked,protocol=run.refresh.checked()
    assert scores["plan"]==locked["identity_sha256"] and [r["case_id"] for r in scores["rows"]]==locked["cases"]
    cases={r["case_id"]:r for r in protocol["cases"]}
    anchors={r["case_id"]:r for r in read(run.refresh.ANCHOR)["rows"] if r["arm"]=="query_free_wrist_alignment"}
    targets=read(run.target_anchor.PLAN)["cases"]
    flips={r["case_id"]:r for r in scores["rows"] if r["suite"]=="plus" and r["refresh"]!=bool(r["native"])}
    complete_rows={r["case_id"]:r for r in old["rows"]}
    assert set(complete_rows)<=set(flips) and len(flips)==scores["metrics"]["plus"]["gains"]+scores["metrics"]["plus"]["regressions"]
    for cid,row in complete_rows.items():
        s=flips[cid]
        assert row["winning_arm"]==("refresh" if s["refresh"] else "native")
        for arm,event in row["events"].items():
            assert sha(event["trace"])==event["sha256"]
    missing=sorted(set(flips)-set(complete_rows))
    sources={str(f):sha(f) for f in (old_path,scores_path,run.PLAN,Path(__file__))}
    specs={}
    for cid in missing:
        s,c,a=flips[cid],cases[cid],anchors[cid]
        task,init=c["task_index"],c["spec"]["init_state_id"]
        target=targets[f"clean_t{task:02d}_i{init:02d}"]["target"]
        fresh,=run.refresh.OUT.glob(f"shard*/{cid}")
        pair=dict(native=run.artifact(Path(a["metadata"]).parent,bool(s["native"]),s["native_steps"],a["executed_action_array_sha256"],c),
                  refresh=run.artifact(fresh,s["refresh"],s["refresh_steps"],s["executed_sha256"],c))
        base=run.VENDOR/"libero/libero"
        name=c["spec"]["base_task_name"]
        init_file=base/"init_files/libero_10"/(name+".pruned_init")
        bddl=base/"bddl_files/libero_10"/(name+".bddl")
        artifacts=[Path(c["canonical_start_reference"]),init_file,bddl]
        for record in pair.values():
            artifacts.extend(Path(record["path"])/k for k in ("actions.npy","initial_sim_state.npy","metadata.json","raw_initial_state_guard.json"))
        sources.update({str(f):sha(f) for f in artifacts})
        specs[cid]=dict(case=c,target=target,initial=str(init_file),bddl=str(bddl),records=pair)
    path=run.BASE/f"CPU_{os.environ['SLURM_JOB_ID']}_final"
    path.mkdir()
    manifest=dict(utc=now(),all_flips=sorted(flips),added=missing,replay_plan=previous["identity_sha256"],sources=sources)
    manifest["identity_sha256"]=digest(manifest)
    write(path/"plan.json",manifest)
    os.environ["LIBERO_CONFIG_PATH"]=str(run.ROOT/"phase1/configs/libero")
    sys.path.insert(0,str(run.VENDOR))
    prepare_simulator_logging(path)
    for cid,entry in specs.items():
        measured={}
        for arm,data in entry["records"].items():
            trace=path/f"{cid}_{arm}.json"
            event=run.simulate(entry,data,trace)
            measured[arm]=dict(event,trace=str(trace),sha256=sha(trace),command_sha256=data["action_sha256"])
        winner=next(k for k,a in entry["records"].items() if a["score"])
        complete_rows[cid]=dict(case_id=cid,category=entry["case"]["category"],winning_arm=winner,target=entry["target"],events=measured)
        print("FINAL_CHANGE_REPLAY",cid,winner,flush=True)
    assert set(complete_rows)==set(flips)
    assert all(sha(f)==h for f,h in sources.items())
    regressions=[r for r in complete_rows.values() if r["winning_arm"]=="native"]
    fields=("first_contact","sustained_bilateral","moved_2cm")
    counts={k:sum(r["events"]["refresh"][k] is not None for r in regressions) for k in fields}
    counts["stable_grasp_and_transport"]=sum(all(r["events"]["refresh"][k] is not None for k in fields[1:]) for r in regressions)
    write(run.BASE/"verified_full.json",dict(utc=now(),pairs=len(flips),additional_pairs=len(missing),plus_cases_scored=120,
          flip_outcomes=dict(Counter(r["winning_arm"] for r in complete_rows.values())),
          regression_retained_stages=counts,only_archived_actions=True,no_new_scored_rollouts=True,
          plan=str(path/"plan.json"),sources=sources,rows=list(complete_rows.values())))
    print("ALL_CHANGE_REPLAY_COMPLETE",len(flips),counts,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("score_audit_job")
    complete(cli.parse_args().score_audit_job)
