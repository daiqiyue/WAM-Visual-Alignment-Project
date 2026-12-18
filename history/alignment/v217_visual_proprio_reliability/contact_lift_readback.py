"""Audit simulator commands and branches of the frozen contact-lift experiment."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from v33.common import digest, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v166_clean_object_motion_readout.probe import read
from v218_proprio_memory_projection.paired_coc_readback import verify


ROOT = Path(__file__).resolve().parent / "contact_observability/lift_policy"


def check_events(row, threshold):
    directory = Path(row["path"])
    assert read(directory / "reset.json")["contact_history_cleared"]
    guard = read(directory / "canonical_start_guard.json")["separate_same_node_anchor"]
    assert guard["repetitions"] == 2 and guard["policy_actions"] == 0
    assert guard["anchor"]["actual"] == row["state"]
    resets = read(directory / "reset_attempts.json")
    assert resets["camera_replacements"] == 0 and resets["attempts"]
    assert all(r["policy_actions_before"] == 0 and r["state_and_instruction_exact"] for r in resets["attempts"])
    assert all(resets["attempts"][-1]["fields"].values())
    path = directory / "contact_lift_actions.json"
    if not path.exists():
        return [], None
    execution = np.load(directory / "actions.npy", allow_pickle=False)
    record = read(path)
    assert record["arm"] == row["arm"] != "native"
    events = record["events"]
    replans = [event["replan"] for event in events]
    assert replans == sorted(set(replans))
    for event in events:
        step = event["replan"] * 8
        assert step < len(execution) and event["new_draws"] == 2
        assert event["upward_before"] >= threshold and event["additional_sampling_seconds"] >= 0
        probability = event["estimated_stable_grip"]
        assert 0 <= probability <= 1
        if row["arm"] == "contact_lift_resample":
            assert probability < .5
        if event["choice"] == -1:
            assert event["upward_before"] == event["upward_executed"]
        else:
            assert event["choice"] in (0, 1) and event["upward_executed"] < threshold
        if step + 4 <= len(execution):
            assert np.isclose(float(execution[step:step + 4, 2].mean()), event["upward_executed"], atol=1e-6)
    return events, sha(path)


def summarize(groups, arms):
    result = {"cases": len(groups), "arms": {}}
    for arm in arms:
        trials = [group[arm] for group in groups]
        events = [event for row in trials for event in row["events"]]
        result["arms"][arm] = dict(
            successes=sum(row["success"] for row in trials),
            triggered_cases=sum(bool(row["events"]) for row in trials),
            accepted_cases=sum(any(event["choice"] >= 0 for event in row["events"]) for row in trials),
            extra_sampling_seconds=sum(event["additional_sampling_seconds"] for event in events),
            draws=sum(event["new_draws"] for event in events),
            wins=[g[arm]["case"] for g in groups if g[arm]["success"] and not g["native"]["success"]],
            losses=[g[arm]["case"] for g in groups if not g[arm]["success"] and g["native"]["success"]],
        )
    return result


def renderer_exit_only(job, status, all_trials_present):
    if status != ("FAILED", "1:0") or not all_trials_present:
        return None
    logfile = ROOT / f"eval-{job}.log"
    text = logfile.read_text()
    trace = text.split("Traceback (most recent call last):")
    if len(trace) != 2 or "paired_anchored.py" not in trace[1]:
        return None
    final = trace[1].split("---------------------------------------",1)[0].strip()
    if not final.endswith("assert worker.exitcode==0\nAssertionError"):
        return None
    return logfile


def main():
    plan = read(ROOT / "plan.json")
    identity = plan["identity_sha256"]
    assert identity == digest({k: v for k, v in plan.items() if k != "identity_sha256"})
    assert all(sha(f) == h for f, h in plan["sources"].items())
    assert plan["new_training_updates"] == plan["shared_writes"] == 0 and not plan["fitted_on_plus"]
    dispatch = read(ROOT / "dispatch.json")
    assert dispatch["plan"] == identity and set(dispatch["shards"]) == {"0", "1", "2"}
    arms = plan["arm_order"]
    pairs, jobs, sources, archived, covered_shards = {}, {}, {}, {}, set()
    blocks = 0
    for label, job in dispatch["shards"].items():
        shard = int(label)
        status = observe(job)
        jobs[job] = status
        finished = status == ("COMPLETED", "0:0")
        path = ROOT / f"GPU_{job}" / ("completed.json" if finished else "progress.json")
        if not path.exists():
            assert not finished
            continue
        report = read(path)
        expected = plan["full_cases"][shard * 20:(shard + 1) * 20]
        assert (report["job"], report["plan"], report["shard"]) == (job, identity, shard)
        assert report["shared_writes"] == report["training_updates"] == 0
        groups = defaultdict(dict)
        for row in report["rows"]:
            case, arm = row["case"], row["arm"]
            assert case in expected and arm in arms and arm not in groups[case]
            groups[case][arm] = row
        full_shard = set(groups) == set(expected) and all(set(group) == set(arms) for group in groups.values())
        if finished:
            assert full_shard
        archive_log = renderer_exit_only(job, status, full_shard)
        previous_blocks = blocks
        for case, group in groups.items():
            if set(group) != set(arms):
                continue
            assert all(row["state"] == group["native"]["state"] for row in group.values())
            for row in group.values():
                blocks += verify(row, plan)
                events, event_sha = check_events(row, plan["lift_mean_z_threshold"])
                row.update(events=events, event_sha256=event_sha)
            pairs[case] = group
        sources[str(path)] = sha(path)
        if archive_log is not None:
            verified = dict(job=job, scheduler_state=list(status), original_exit_retained=True,
                            complete_rollouts=len(report["rows"]), verified_action_blocks=blocks-previous_blocks,
                            report=str(path), report_sha256=sha(path), log_sha256=sha(archive_log),
                            missing_post_shutdown_model_fingerprint=True, replayed_cases=0)
            receipt = ROOT/f"verified_archive_{job}.json"
            if receipt.exists():
                assert read(receipt) == verified
            else:
                write(receipt,verified)
            archived[job] = verified
            sources[str(receipt)] = sha(receipt)
        if finished or archive_log is not None:
            covered_shards.add(shard)
    categories = defaultdict(list)
    for case in plan["full_cases"]:
        if case in pairs:
            categories[pairs[case]["native"]["category"]].append(pairs[case])
    metric = {cat: summarize(groups, arms) for cat, groups in categories.items()}
    result = dict(full_protocol=len(pairs) == 60 and covered_shards == {0,1,2},
                  plan=identity, jobs=jobs, complete_action_blocks=blocks, exact_case_triplets=len(pairs),
                  archived_renderer_exits=archived, metrics=metric, source_sha256=sources, pairs=pairs)
    output = ROOT / f"verified_{len(pairs)}_{digest(result)[:12]}.json"
    if not output.exists():
        write(output, result)
    print(output, metric, flush=True)


if __name__ == "__main__":
    main()
