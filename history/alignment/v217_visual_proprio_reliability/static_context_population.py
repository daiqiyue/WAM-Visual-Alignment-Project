"""Expand clean scene labels to all available independently registered demonstrations."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from v33.common import ROOT, digest, now, sha, write
from v201_clean_foreground_support import masks

from . import static_context_labels as labels


BASE = labels.BASE / "population"
PLAN = BASE / "plan.json"


def freeze():
    original = masks.checked()
    receipt_path = masks.BASE / "verified.json"
    receipt = masks.read(receipt_path)
    assert receipt["original_clean_only"] and receipt["plan"] == original["identity_sha256"]
    eligible = defaultdict(lambda: defaultdict(set))
    for filename, expected in receipt["sources"].items():
        assert sha(filename) == expected
        for row in masks.read(filename)["rows"]:
            eligible[row["episode"]][row["frame"]].add(row["camera"])
    split_path = ROOT / "dataset_split_v3.json"
    splits = {ep["episode_index"]: (ep["split"], ep["task_index"]) for ep in masks.read(split_path)["episodes"]}
    tasks = []
    episodes = {}
    total = Counter()
    for entry in original["tasks"]:
        selected = []
        for case in entry["cases"]:
            episode, split = (case["replay"][k] for k in ("episode", "split"))
            assert splits[episode] == (split, entry["task"]) and episode not in episodes
            frames = sorted(eligible[episode])
            if not frames:
                continue
            # Preserve phases across the accepted original timeline, with no
            # filtering by predicted actions, control success, or texture.
            chosen = {frames[(len(frames)-1)*i//4] for i in range(5)}
            assert chosen <= set(case["frames"])
            selected.append(dict(case, frames={str(t): sorted(eligible[episode][t]) for t in sorted(chosen)}))
            episodes[episode] = split
            total[split] += len(chosen)
        tasks.append(dict(entry, cases=selected))
    assert set(episodes) == {key for key, per_frame in eligible.items() if per_frame}
    evidence = [Path(__file__), Path(labels.__file__), BASE / "LABEL_GPU.sbatch", masks.PLAN, receipt_path,
                split_path, labels.BASE / "coverage_verified.json", labels.BASE / "work_surface/independent_readback.json"]
    plan = dict(utc=now(), tasks=tasks, source_splits=dict(Counter(episodes.values())), selected_frames=dict(total),
                sources={str(path): sha(path) for path in evidence}, selection="all registered original episodes, five deterministic temporal points",
                original_clean_only=True, writable_team_data_bytes=0, new_policy_rollouts=0, policy_updates=0)
    plan["identity_sha256"] = digest(plan)
    assert not PLAN.exists()
    write(PLAN, plan)
    print(PLAN, plan["source_splits"], plan["selected_frames"], flush=True)


def replay():
    with patch.multiple(labels, BASE=BASE, PLAN=PLAN):
        labels.replay()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--freeze", action="store_true")
    freeze() if cli.parse_args().freeze else replay()
