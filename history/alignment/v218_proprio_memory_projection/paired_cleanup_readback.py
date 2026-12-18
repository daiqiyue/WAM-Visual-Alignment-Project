"""Certify a fully scored shard when renderer teardown alone failed."""

from argparse import ArgumentParser

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe

from .paired_anchored import ROOT, checked
from .paired_coc import read
from .paired_coc_readback import verify


def validate(shard):
    plan,strict=checked()
    table=read(ROOT/"dispatch.json")
    assert table["plan"]==plan["identity_sha256"]
    job=table["shards"][str(shard)]["job"]
    assert observe(job)==("FAILED","1:0")
    log=ROOT/f"score-{job}.log"
    text=log.read_text()
    assert text.count("Traceback (most recent call last):")==1
    assert "assert worker.exitcode==0\nAssertionError" in text
    receipt=ROOT/f"GPU_{job}/progress.json"
    source=read(receipt)
    assert source["plan"]==plan["identity_sha256"] and source["job"]==job and source["shard"]==shard
    expected=[key for key in plan["full_cases"][20*shard:20*(shard+1)] if key not in plan["smoke_cases"]]
    grouped={}
    blocks=0
    for row in source["rows"]:
        group=grouped.setdefault(row["case"],{})
        assert row["arm"] in plan["arm_order"] and row["arm"] not in group
        group[row["arm"]]=row
        p=plan if row.get("trial_protocol")==plan["identity_sha256"] else strict
        blocks+=verify(row,p)
    assert set(grouped)==set(expected) and all(set(rows)==set(plan["arm_order"]) for rows in grouped.values())
    for group in grouped.values():
        states=[r["state"] for r in group.values()]
        assert all(s==states[0] for s in states)
    output=ROOT/f"verified_archive_shard{shard}_{job}.json"
    assert not output.exists()
    write(output,dict(utc=now(),job=job,shard=shard,plan=plan["identity_sha256"],legacy_job_still_failed=True,
                      completed_policy_rollouts=len(source["rows"]),validated_complete_blocks=blocks,
                      cause="renderer worker exit assertion after all scored trajectories",
                      report_path=str(receipt),report_sha256=sha(receipt),log_sha256=sha(log),
                      original_final_checkpoint_digest_not_reported=True,reexecuted_cases=0))
    print(output,len(source["rows"]),blocks,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--shard",required=True,type=int,choices=range(7))
    validate(cli.parse_args().shard)
