"""Count real empty-close and subsequent contact sequences in original clean demonstrations."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from v33.common import ROOT, sha, write
from v166_clean_object_motion_readout.probe import read


BASE = Path(__file__).resolve().parent / "contact_observability"


def close_segments(actions):
    closed = actions[:, 6] == 0
    starts = np.flatnonzero(closed & ~np.r_[False, closed[:-1]])
    stops = np.flatnonzero(closed & ~np.r_[closed[1:], False]) + 1
    return list(zip(starts.tolist(), stops.tolist()))


def episode_sequences(actions, rows):
    # Use the eight-step cadence available to the deployed policy.
    labels = {row["frame"]: row["held"] for row in rows if row["frame"] >= 16 and row["frame"] % 8 == 0}
    segments = close_segments(actions)
    windows = [[dict(frame=t, held=value) for t, value in sorted(labels.items()) if start <= t < stop]
               for start, stop in segments]
    events = []
    for index, (start, stop) in enumerate(segments):
        values = windows[index]
        if not values or values[0]["held"]:
            continue
        first = values[0]["frame"]
        stable = [row["frame"] for row in values if row["held"]]
        # Require consecutive actual measurements, with no missing intermediate replan.
        two_empty = len(values) >= 2 and values[1] == dict(frame=first + 8, held=0)
        following = [row["frame"] for row in windows[index + 1] if row["held"]] if index + 1 < len(windows) else []
        events.append(dict(close_start=start, close_stop=stop, first_empty=first,
                           two_empty=two_empty, measured_windows=values,
                           stable_in_same_close=stable[0] if stable else None,
                           next_close_start=segments[index + 1][0] if index + 1 < len(segments) else None,
                           stable_in_next_close=following[0] if following else None))
    return events, len(segments), sum(bool(group) for group in windows)


def outcome(event):
    if event["stable_in_same_close"] is not None:
        return "became_stable_in_same_close"
    following = event["stable_in_next_close"]
    if following is not None and 0 < following - event["close_stop"] <= 48:
        return "stable_in_next_close_within_48_steps"
    return "no_measured_stable_in_either_window"


def run():
    source = BASE / "verified_contact_readout.json"
    report = read(source)
    assert report["only_original_clean"] and report["policy_updates"] == report["scored_rollouts"] == 0
    manifest = ROOT / "dataset_split_v3.json"
    data = read(manifest)
    dataset = ROOT / "phase1/assets" / data["repo_id"] / "data/chunk-000"
    outcomes = defaultdict(Counter)
    coverage = defaultdict(Counter)
    source_digests = {str(path): sha(path) for path in (source, manifest)}
    all_events = []
    seen = set()
    for filename, fingerprint in report["source_sha256"].items():
        path = Path(filename)
        assert sha(path) == fingerprint
        artifact = read(path)
        source_digests[str(path)] = fingerprint
        by_episode = defaultdict(list)
        for row in artifact["rows"]:
            by_episode[row["episode"]].append(row)
        for e in artifact["episodes"]:
            if not e["completed_expert_replay"]:
                continue
            episode, split = e["episode"], e["split"]
            assert episode not in seen and split in ("train", "validation")
            seen.add(episode)
            action_path = dataset / f"episode_{episode:06d}.parquet"
            actions = np.asarray(pq.read_table(action_path, columns=["action"])["action"].to_pylist())
            assert actions.ndim == 2 and actions.shape[1] == 7 and np.isin(actions[:, 6], (0, 1)).all()
            rows = by_episode[episode]
            if rows:
                assert {row["split"] for row in rows} == {split}
            events, segments, supported = episode_sequences(actions, rows)
            summary = coverage[split]
            summary["verified_episodes"] += 1
            summary["close_segments"] += segments
            summary["close_segments_with_physics_labels"] += supported
            summary["episodes_with_empty_first"] += bool(events)
            for event in events:
                label = outcome(event)
                outcomes[split + "_first_empty"][label] += 1
                if event["two_empty"]:
                    outcomes[split + "_two_consecutive_empty"][label] += 1
                all_events.append(dict(event, episode=episode, split=split, task=artifact["task"], outcome=label))
    result = dict(scope="original clean demos; archived physics labels, no new policy or simulator run",
                  frame_stride=8, next_close_limit_steps=48, same_object_identity_available=False,
                  coverage=coverage, outcomes=outcomes, source_sha256=source_digests, events=all_events)
    output = BASE / "clean_regrasp_coverage.json"
    if output.exists():
        assert read(output) == result
    else:
        write(output, result)
    print(output, dict(coverage), dict(outcomes), flush=True)


if __name__ == "__main__":
    run()
