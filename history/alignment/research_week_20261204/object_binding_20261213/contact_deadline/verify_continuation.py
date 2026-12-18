"""Independently check native handoff paths and summarize matched continuation outcomes."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from continue_native import HERE, MAX_STEPS, ORIGINS, REPLAN, command_digest, filehash, read, write


def read_arm(folder,item,condition,branch,row):
    cid = item["item"]["case"]["case_id"]
    assert row == read(folder/f"{cid}-{condition}.json")
    commands = np.load(folder/f"{cid}-{condition}.npy",allow_pickle=False)
    witness = item["witness"][branch]
    source = item["registry"]["anchors"][branch]
    anchor = row["anchor"]
    assert (row["case"],row["condition"],row["branch"]) == (cid,condition,branch)
    assert commands.shape==(row["steps"],7) and 0 < anchor <= row["steps"] <= MAX_STEPS
    assert np.isfinite(commands).all() and np.isin(commands[:,6],(-1,1)).all()
    assert row["executed_sha256"]==command_digest(commands)
    assert row["handoff_prefix_sha256"]==command_digest(commands[:anchor])==source["restart_prefix_sha256"]
    assert row["handoff_physics_sha256"]==witness["restart_simulator_state_sha256"]
    assert row["handoff_goals"]==witness["goals"]
    assert row["success"]==all(goal["satisfied"] for goal in row["terminal_goals"])
    if row["success"]:
        assert row["terminal_mug"] and row["terminal_other"]
    assert row["reason"]!="520_step_limit" or row["steps"]==MAX_STEPS

    packets = row["packets"]
    first = packets[0]
    assert first["step"]==anchor and first["observed_hashes"]==row["handoff_observation_sha256"]
    assert first["action_sha256"]==row["first_packet_sha256"]
    assert len({q["step"] for q in packets})==len(packets)
    for record in packets:
        effective_slot = (record["step"]-anchor)//REPLAN
        assert anchor<=record["step"]<row["steps"]
        assert record["video_seed"]==7+effective_slot and record["action_seed"]==8+effective_slot
        assert len(record["observed_hashes"])==3 and len(record["action_sha256"])==64
    delayed = condition=="live_delayed"
    assert first["shadow"]==delayed and row["shadow_only"]==delayed
    assert not any(packet["shadow"] for packet in packets[1:])
    if delayed and (source["observed_source_end"] == MAX_STEPS or source["terminal_success"]):
        assert row["executed_sha256"]==source["full_tape_sha256"]
        assert row["success"]==source["terminal_success"]
        assert len(packets)==1 and row["first_native_executed_at"] is None
    if not delayed:
        assert row["first_native_executed_at"]==anchor
        assert [packet["step"] for packet in packets]==list(range(anchor,row["steps"],REPLAN))
    return commands


def compare(plan,folder,output):
    lock = read(plan)
    receipt = read(folder/"verified.json")
    assert receipt["plan_sha256"]==filehash(plan) and receipt["training_updates"]==0
    assert receipt["protected_cases_read"]==0 and receipt["cases"]==len(lock["cases"])
    assert receipt["verified_live_handoff_packet_matches"]==len(lock["cases"])
    records = {(r["case"],r["condition"]):r for r in receipt["rows"]}
    assert set(records)=={(cid,name) for cid in lock["cases"] for name,_ in ORIGINS}
    summary = []
    for cid,item in lock["cases"].items():
        cmds = {a:read_arm(folder,item,a,b,records[cid,a]) for a,b in ORIGINS}
        original = {a:records[cid,a] for a,_ in ORIGINS}
        ref = original["live_delayed"]
        fresh = original["live_immediate"]
        for key in ("handoff_observation_sha256","handoff_physics_sha256","first_packet_sha256"):
            assert ref[key]==fresh[key]
        shared = min(len(cmds["live_immediate"]),len(cmds["live_delayed"]))
        different = np.flatnonzero(np.any(cmds["live_immediate"][:shared]!=cmds["live_delayed"][:shared],axis=1))
        assert not len(different) or different[0]>=ref["anchor"]
        summary.append(dict(case=cid,raw_start=item["registry"]["raw_start"],anchor=ref["anchor"],
                            earliest_paired_change=int(different[0]) if len(different) else None,
                            outcomes={a:{k:r[k] for k in ("success","steps","terminal_mug","terminal_other","detached_mug_last_8")}
                                      for a,r in original.items()}))
    outcome = dict(
        scope=lock["scope"],job=receipt["job"],plan_sha256=filehash(plan),
        source_sha256=filehash(folder/"verified.json"),
        results=summary,total=len(summary),matched_handoff_and_first_shadow=len(summary),training_updates=0,
        reserved_cases_opened=0,
    )
    write(output,outcome)
    for item in summary:
        print(item["case"],item["anchor"],item["earliest_paired_change"],item["outcomes"])


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--folder",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    compare(args.plan,args.folder,args.out)
