"""Verify completed same-device triplets across the original and local-anchor jobs."""

from collections import defaultdict
from pathlib import Path

from v33.common import digest, now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe

from . import paired_coc as base
from .paired_anchored import ROOT, archived_triplets, checked
from .paired_coc_readback import verify
from .paired_recovery import ROOT as RECOVERY
from .paired_reset_retry import ROOT as RETRY


def tally(rows):
    return dict(cases=len(rows),successes={arm:sum(g[arm]["success"] for g in rows) for arm in base.ARMS},
                paired={arm:dict(gains=[g[arm]["case"] for g in rows if g[arm]["success"] and not g["native"]["success"]],
                                 losses=[g[arm]["case"] for g in rows if not g[arm]["success"] and g["native"]["success"]])
                        for arm in base.ARMS[1:]},
                filter_triggered_cases=sum(g["gripper_filter"]["gripper_commands_changed"]>0 for g in rows),
                projection_triggered_cases=sum(g["visual_projection"]["projected_blocks"]>0 for g in rows))


def main():
    plan,old=checked()
    jobs=base.read(ROOT/"dispatch.json")
    assert jobs["plan"]==plan["identity_sha256"] and set(jobs["shards"])==set(map(str,range(7)))
    archive=base.read(RECOVERY/"paired_coc_dispatch.json")
    retry_path=RETRY/"dispatch.json"
    retry_jobs=base.read(retry_path)["shards"] if retry_path.exists() else {}
    variants={p["identity_sha256"]:p for p in (old,plan)}
    if retry_jobs:
        retry=base.read(RETRY/"plan.json")
        assert retry["previous_anchored_id"]==plan["identity_sha256"]
        assert all(sha(f)==h for f,h in retry["sources"].items())
        assert retry["first_camera_pixels_ever_replaced"] is False
        variants[retry["identity_sha256"]]=retry
    assert observe(archive["smoke"])==("COMPLETED","0:0")
    smoke=RECOVERY/f"PAIRED_{archive['smoke']}"/"completed.json"
    prefix=base.read(smoke)
    assert prefix["recovered_from_rollout_job"]==archive["original_smoke"] and prefix["new_rollouts_in_recovery"]==0
    pairs=defaultdict(dict)
    source={str(smoke):sha(smoke)}
    blocks=0

    def add(rows,expected,complete):
        nonlocal blocks
        grouped=defaultdict(dict)
        for row in rows:
            case,arm=row["case"],row["arm"]
            assert case in expected and arm in base.ARMS and arm not in grouped[case]
            grouped[case][arm]=row
        if complete:
            assert set(grouped)==set(expected) and all(set(group)==set(base.ARMS) for group in grouped.values())
        for case,group in grouped.items():
            if set(group)!=set(base.ARMS):
                continue
            assert case not in pairs
            assert all(r["state"]==group["native"]["state"] for r in group.values())
            assert all((r["category"],r["suite"])==(group["native"]["category"],group["native"]["suite"]) for r in group.values())
            assert len({r.get("trial_protocol",old["identity_sha256"]) for r in group.values()})==1
            for arm,row in group.items():
                relevant=variants[row.get("trial_protocol",old["identity_sha256"])]
                blocks+=verify(row,relevant)
                if relevant is not old:
                    guard=base.read(Path(row["path"])/"canonical_start_guard.json")
                    evidence=guard["separate_same_node_anchor"]
                    assert evidence["repetitions"]==2 and evidence["policy_actions"]==0
                    assert evidence["anchor"]["actual"]==row["state"]
                    if relevant is not plan:
                        used=base.read(Path(row["path"])/"reset_attempts.json")
                        assert used["camera_replacements"]==0
                        assert all(r["policy_actions_before"]==0 and r["state_and_instruction_exact"] for r in used["attempts"])
                        assert all(used["attempts"][-1]["fields"].values())

                pairs[case][arm]=row

    add(prefix["rows"],plan["smoke_cases"],True)
    completed=[]
    cleanup_archives={}
    for label,meta in jobs["shards"].items():
        index=int(label)
        expected=[c for c in plan["full_cases"][20*index:20*(index+1)] if c not in plan["smoke_cases"]]
        job=meta["job"]
        status=observe(job)
        root=ROOT/f"GPU_{job}"
        finished=status==("COMPLETED","0:0")
        published=root/("completed.json" if finished else "progress.json")
        accepted_plan=plan["identity_sha256"]
        recovery_receipt=ROOT/f"verified_archive_shard{index}_{job}.json"
        archived=False
        if status==("FAILED","1:0") and recovery_receipt.exists():
            receipt=base.read(recovery_receipt)
            assert (receipt["plan"],receipt["job"],receipt["shard"])==(accepted_plan,job,index)
            assert receipt["legacy_job_still_failed"] and receipt["reexecuted_cases"]==0
            assert receipt["original_final_checkpoint_digest_not_reported"]
            assert receipt["completed_policy_rollouts"]==len(expected)*len(base.ARMS)
            assert Path(receipt["report_path"])==published and receipt["report_sha256"]==sha(published)
            assert receipt["log_sha256"]==sha(ROOT/f"score-{job}.log")
            archived=True
        if label in retry_jobs:
            fresh=retry_jobs[label]
            assert fresh["earlier_job"]==job
            attempt=observe(fresh["job"])
            retry_finished=attempt==("COMPLETED","0:0")
            candidate=RETRY/f"GPU_{fresh['job']}"/("completed.json" if retry_finished else "progress.json")
            if candidate.exists():
                assert not archived, "A fully archived shard should never be rescored"
                job=fresh["job"]
                finished=retry_finished
                published=candidate
                accepted_plan=retry["identity_sha256"]
        if published.exists():
            result=base.read(published)
            assert result["plan"]==accepted_plan and result["job"]==job and result["shard"]==index
            assert result["shared_writes"]==result["training_updates"]==0
            source[str(published)]=sha(published)
            prior_blocks=blocks
            add(result["rows"],expected,finished or archived)
            if archived:
                assert blocks-prior_blocks==receipt["validated_complete_blocks"]
                source[str(recovery_receipt)]=sha(recovery_receipt)
                cleanup_archives[index]=job
        elif finished:
            raise AssertionError(f"Completed job has no receipt: {job}")
        else:
            earlier=observe(meta["earlier_job"])
            if earlier[0] not in ("FAILED","COMPLETED"):
                continue
            rows,previous=archived_triplets(index,plan,old)
            assert previous==meta["earlier_job"]
            archive_path=RECOVERY/f"PAIRED_{previous}"/("completed.json" if earlier==("COMPLETED","0:0") else "progress.json")
            if archive_path.exists():
                source[str(archive_path)]=sha(archive_path)
            add(rows,expected,False)
        if finished:
            completed.append(index)

    groups=defaultdict(list)
    selected=[c for c in plan["full_cases"] if c in pairs]
    for case in selected:
        pair=pairs[case]
        row=pair["native"]
        groups[row["category"]].append(pair)
        if row["suite"]=="plus":
            groups["Plus"].append(pair)
    result={name:tally(group) for name,group in groups.items()}
    fully_scored=sorted(set(completed)|set(cleanup_archives))
    full=len(fully_scored)==7 and len(selected)==140
    identity=digest([selected,sorted(completed),cleanup_archives])[:12]
    path=ROOT/f"verified_{len(selected)}_{identity}.json"
    if not path.exists():
        write(path,dict(utc=now(),plan=plan["identity_sha256"],full_protocol=full,cases=len(selected),completed_shards=completed,
                        fully_scored_shards=fully_scored,archived_after_teardown_failure=cleanup_archives,
                        metrics=result,complete_action_blocks=blocks,sources=source,pairs=dict(pairs)))
    print(path,{k:(v["cases"],v["successes"]) for k,v in result.items()},flush=True)


if __name__=="__main__":
    main()
