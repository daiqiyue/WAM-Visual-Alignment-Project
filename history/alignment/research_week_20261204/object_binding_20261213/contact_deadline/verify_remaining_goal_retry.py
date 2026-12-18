"""Check the frozen prompt-only comparison independently against its paired full-instruction runs."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from continue_native import command_digest, filehash, read, write
from remaining_goal_retry import BASE_JOB, HERE, LOCK


def compare(folder,output):
    lock=read(LOCK)
    witness=read(folder/"verified.json")
    assert witness["lock"]==filehash(LOCK)
    assert witness["executed"]==2 and witness["protected_cases_read"]==witness["training_updates"]==0
    results=[]
    for result in witness["results"]:
        cid=result["case"]
        assert result==read(folder/f"{cid}.json")
        full=read(BASE_JOB/f"{cid}-live_immediate.json")
        assert result["new_instruction"]==lock["instructions"][cid]
        for name in ("handoff_observation_sha256","handoff_physics_sha256","handoff_prefix_sha256","handoff_goals","anchor"):
            assert result[name]==full[name]
        assert result["baseline_success"]==full["success"] and result["baseline_terminal_other"]==full["terminal_other"]
        assert result["first_packet_sha256"]==result["packets"][0]["sha256"]
        assert result["success"]==all(x["satisfied"] for x in result["terminal_goals"])
        assert len(result["terminal_goals"])==2
        assert [p["step"] for p in result["packets"]]==list(range(result["anchor"],result["steps"],8))
        assert all(p["seed"]==7+i for i,p in enumerate(result["packets"]))
        baseline=np.load(BASE_JOB/f"{cid}-live_immediate.npy",allow_pickle=False)
        new=np.load(folder/f"{cid}.npy",allow_pickle=False)
        anchor=result["anchor"]
        assert command_digest(new)==result["executed_sha256"]
        np.testing.assert_array_equal(baseline[:anchor],new[:anchor])
        paired_end=min(len(baseline),len(new))
        changed=np.flatnonzero(np.any(baseline[:paired_end]!=new[:paired_end],axis=1))
        assert not len(changed) or changed[0]>=anchor
        results.append(dict(case=cid,anchor=anchor,first_prompt_action_change=int(changed[0]) if len(changed) else None,
                            full_instruction={k:full[k] for k in ("success","terminal_mug","terminal_other","steps")},
                            remaining_instruction={k:result[k] for k in ("success","terminal_mug","terminal_other","steps")}))
    assert {r["case"] for r in results}==set(lock["cases"])
    write(output,dict(same_handoff=2,source=filehash(folder/"verified.json"),results=results,
                      cohort="two purpose-selected exposed cases",training_updates=0))
    for paired in results:
        print(paired)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--folder",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    opt=parser.parse_args()
    compare(opt.folder,opt.out)
