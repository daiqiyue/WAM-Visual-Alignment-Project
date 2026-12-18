"""Independently read the completed all-reader clean action and gradient measurements."""

from collections import Counter, defaultdict
from statistics import mean, median
import subprocess

from v33.common import now, sha, write
from v222_clean_surface_coverage.coverage import BASE, read


def by_episode(items):
    episodes = [row["example"]["episode"] for row in items]
    assert len(episodes) == len(set(episodes))
    return set(episodes)


def validation(items):
    metrics = {}
    native = [r["arms"]["native"]["mae"] for r in items]
    for arm in ("native", "first_surface", "all_surface", "all_control"):
        observations = [r["arms"][arm] for r in items]
        delta = [r["mae"] - reference for r, reference in zip(observations,native,strict=True)]
        metrics[arm] = dict(mean_mae=mean(r["mae"] for r in observations),
                            mean_mae_change=mean(delta), worse_episodes=sum(x > 0 for x in delta))
        if arm != "native":
            metrics[arm].update(median_prefix_xyz_rms=median(r["first_four_xyz_rms"] for r in observations),
                                episodes_with_gripper_changes=sum(r["gripper_changes"] > 0 for r in observations))
    return metrics


def gradient(items):
    assert all(r["primary"] > 0 and r["auxiliary"] > 0 and -1.00001 <= r["cosine"] <= 1.00001 for r in items)
    assert all(r["ratio"] == r["auxiliary"] / r["primary"] for r in items)
    return dict(median_ratio=median(r["ratio"] for r in items),
                median_cosine=median(r["cosine"] for r in items),
                negative_cosine=sum(r["cosine"] < 0 for r in items),
                by_task={str(task):sum(r["example"]["task"] == task for r in items) for task in range(10)})


def run():
    receipt_path = BASE / "probe_submission.json"
    receipt = read(receipt_path)
    job = receipt["job"]
    status = subprocess.check_output(["sacct","-X","-n","-P","-j",job,"-o","JobID,State,ExitCode,ElapsedRaw"],text=True).strip()
    handle, state, code, seconds = status.split("|")
    assert (handle, state, code) == (job, "COMPLETED", "0:0")
    assert all(sha(path) == fingerprint for path, fingerprint in receipt["sources"].items())
    location = BASE / f"PROBE_{job}"
    outcome_path, selection_path, labels_path = location/"completed.json", location/"selected.json", BASE/"verified.json"
    result, selection, labels = [read(path) for path in (outcome_path,selection_path,labels_path)]
    assert result["job"] == job and selection["label"] == labels["identity_sha256"]
    assert result["new_rollouts"] == result["policy_updates"] == result["shared_writes"] == 0
    train, held = result["gradient"], result["validation"]
    assert [r["example"] for r in train] == selection["train"]
    assert [r["example"] for r in held] == selection["independent_validation"]
    assert not by_episode(train) & by_episode(held)
    for split, measured in (("train",train),("validation",held)):
        allowed = {(r["episode"],r["frame"],r["view"]):r for r in labels["eligible_masks"][split]}
        for element in measured:
            row=element["example"]
            assert row==allowed[(row["episode"],row["frame"],row["view"])] and row["split"]==split
    action = validation(held)
    assert all(result["validation_mae"][arm] == item["mean_mae"] for arm,item in action.items())
    derivative = gradient(train)
    assert derivative["median_ratio"] == result["median_gradient_ratio"] and derivative["median_cosine"] == result["median_gradient_cosine"]
    by_camera = defaultdict(list)
    for row in held:
        by_camera[row["example"]["view"]].append(row)
    artifact = dict(utc=now(),job=job,gpu_allocated_seconds=int(seconds),checkpoint=result["checkpoint"],
                    original_training_episodes=len(train),independent_validation_episodes=len(held),
                    validation_tasks=dict(Counter(r["example"]["task"] for r in held)),
                    validation=action,validation_by_camera={camera:validation(rows) for camera,rows in by_camera.items()},
                    gradients=derivative,source_sha256={str(p):sha(p) for p in (receipt_path,outcome_path,selection_path,labels_path)},
                    policy_updates=0,new_scored_rollouts=0)
    output=BASE/f"verified_probe_{job}.json"
    assert not output.exists()
    write(output,artifact)
    print(output,len(train),len(held),action,derivative,flush=True)


if __name__ == "__main__":
    run()
