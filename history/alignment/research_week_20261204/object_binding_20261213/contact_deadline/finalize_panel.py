"""Combine only verified action records from completed original and resumed shards."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

import continuation_panel as panel
from recover_panel import PAIR_FIELDS, checked_rows
from continue_native import HERE, ORIGINS, filehash, read


def recovery_records(protocol,job):
    folder=HERE/f"recovery_GPU_{job}"
    proof=read(folder/"verified.json")
    assert str(proof["job"])==str(job)
    assert proof["training_updates"]==proof["protected_cases_read"]==0
    retry=Path(proof["retry_lock"])
    assert filehash(retry)==proof["retry_sha256"]
    lock=read(retry)
    original=Path(lock["original_plan"])
    assert filehash(original)==lock["plan_sha256"]==proof["plan_sha256"]
    plan=read(original)
    assert set(plan["cases"]) in [set(g) for g in protocol["groups"]]
    retained=HERE/f"continue_GPU_{lock['failed_job']}"
    for name,assets in lock["assets"].items():
        assert all(filehash(retained/f"{name}{ext}")==checksum for ext,checksum in assets.items())
    used=checked_rows(retained,plan["cases"])
    new=checked_rows(folder,plan["cases"])
    assert {f"{case}-{name}" for case,name in used}==lock["assets"].keys()
    assert not set(used)&set(new)
    rows=used|new
    assert set(rows)=={(case,name) for case in plan["cases"] for name,_ in ORIGINS}
    scopes={}
    for case in plan["cases"]:
        conditions={name:rows[case,name] for name,_ in ORIGINS}
        delayed=conditions["live_delayed"]
        immediate=conditions["live_immediate"]
        assert delayed["handoff_physics_sha256"]==immediate["handoff_physics_sha256"]
        assert delayed["handoff_prefix_sha256"]==immediate["handoff_prefix_sha256"]
        shadow_path=folder/f"{case}-shadow.json"
        if all(delayed[k]==immediate[k] for k in PAIR_FIELDS):
            assert not shadow_path.exists()
        else:
            shadow=read(shadow_path)
            assert (case,"live_delayed") in used and (case,"live_immediate") in new
            assert delayed["first_native_executed_at"] is None
            assert shadow["original_tape_sha256"]==delayed["executed_sha256"]
            assert shadow["actual_commands_added"]==0
            assert shadow["handoff"]=={k:immediate[k] for k in PAIR_FIELDS}
            first=shadow["packets"][0]
            assert len(shadow["packets"])==1 and first["shadow"]
            assert first["step"]==immediate["anchor"] and first["video_seed"]==7 and first["action_seed"]==8
            assert first["action_sha256"]==immediate["first_packet_sha256"]
            assert first["observed_hashes"]==immediate["handoff_observation_sha256"]
        a,b=[
            np.load((retained if (case,name) in used else folder)/f"{case}-{name}.npy",allow_pickle=False)
            for name in ("live_delayed","live_immediate")
        ]
        anchor=delayed["anchor"]
        np.testing.assert_array_equal(a[:anchor],b[:anchor])
        scopes[case]=dict(cases=conditions,source=f"{folder.name};retained={lock['failed_job']}")
    return scopes


if __name__=="__main__":
    original=panel.records

    def records(protocol,jobs):
        results=original(protocol,jobs)
        for job in a.recovered:
            next_rows=recovery_records(protocol,job)
            assert not results.keys() & next_rows.keys()
            results.update(next_rows)
        return results

    p=ArgumentParser()
    p.add_argument("--original",type=int,nargs="+",required=True)
    p.add_argument("--recovered",type=int,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with patch.object(panel,"records",records):
        panel.finalize(a.original,a.out)
