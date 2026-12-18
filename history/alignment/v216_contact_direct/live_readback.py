"""Read back real paired updates without touching the active checkpoints or logs."""

import json
from pathlib import Path
import subprocess

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import read


OUT = Path(__file__).resolve().parent / "production"
ARMS = ("matched_native", "bilateral_contact")


def json_lines(path):
    raw = path.read_bytes()
    # An active append can be sampled between bytes. Include only records ending in LF.
    complete = raw.rsplit(b"\n", 1)[0] if b"\n" in raw else b""
    return [json.loads(line) for line in complete.splitlines()]


def allocation(array, index):
    tag = f"{array}_{index}"
    raw = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", tag,
                                   "-o", "JobID,JobIDRaw,State,ExitCode,NodeList"], text=True)
    rows = [line.split("|") for line in raw.splitlines() if line.split("|", 1)[0] == tag]
    if not rows:
        return None
    fields, = rows
    return dict(array_job=tag, job=fields[1], state=fields[2], exit=fields[3], node=fields[4])


def run():
    plan = read(OUT / "plan.json")
    submit = read(OUT / "submission.json")
    identity = plan["identity_sha256"]
    assert identity == digest({key: val for key, val in plan.items() if key != "identity_sha256"})
    assert submit["plan"] == identity and plan["original_clean_only"] and plan["native_784"]
    assert all(sha(path) == val for path, val in plan["sources"].items())
    results, logs = {}, {}
    for index, arm in enumerate(ARMS):
        alloc = allocation(submit["training"], index)
        if alloc is None:
            results[arm] = dict(scheduler_record_available=False, actual_updates=0)
            continue
        path = OUT / f"GPU_{alloc['job']}_{arm}"
        trace = path / "updates.jsonl"
        old = json_lines(Path(plan["short_traces"][arm]))
        actual = json_lines(trace) if trace.exists() else []
        logs[arm] = actual
        count = min(len(actual), len(old))
        assert actual[:count] == old[:count]
        episodes = set()
        for i, row in enumerate(actual):
            window = plan["schedule"][i]["window"]
            episode, frame = window["episode_index"], window["frame"]
            assert window["split"] == "train" and row["step"] == 10001 + i
            assert row["key"] == f"episode{episode}:frame{frame}"
            episodes.add(episode)
        initial = path / "initial.json"
        if initial.exists():
            assert read(initial) == read(Path(plan["short_initial_checks"][arm]))
        gradients = [row["gradient"] for row in actual if row["gradient"] is not None]
        results[arm] = dict(**alloc, actual_updates=len(actual), old_prefix_exact=count,
                            distinct_train_episodes_seen=len(episodes), starting_validation_exact=initial.exists(),
                            gradient=gradients[0] if gradients else None,
                            latest_actual_step=actual[-1]["step"] if actual else None,
                            update_log=str(trace) if trace.exists() else None)
    if all(len(logs.get(arm, ())) >= 4 for arm in ARMS):
        for a, b in zip(*(logs[arm][:4] for arm in ARMS), strict=True):
            assert all(a[key] == b[key] for key in ("step", "key", "action", "video"))
        assert logs[ARMS[0]][3]["gradient"] is None and logs[ARMS[1]][3]["gradient"]["video_lora_gradient"] > 0
        exact_prefix = True
    else:
        exact_prefix = False
    artifact = dict(plan=identity, arms=results, first_four_common_loss_exact_verified=exact_prefix)
    output = OUT / f"live_readback_{digest(artifact)[:14]}.json"
    if not output.exists():
        write(output, dict(utc=now(), **artifact))
    print(output, artifact, flush=True)


if __name__ == "__main__":
    run()
