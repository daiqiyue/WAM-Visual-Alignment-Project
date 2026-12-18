"""Build an eight-step clean contact forecast benchmark and proprio-only references."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import expit

from v33.common import ROOT, sha, write
from v166_clean_object_motion_readout.probe import read

from .contact_observability import logistic, metrics
from .contact_replan import replan_features


BASE = Path(__file__).resolve().parent / "contact_observability"
REPLAN = 8
FUTURE_OFFSETS = (REPLAN, 2 * REPLAN)


def forecast_examples(event, labels, episode_length):
    frame, stop = event["first_empty"], event["close_stop"]
    future = [frame + step for step in FUTURE_OFFSETS if frame + step < stop]
    if any(labels.get(t) == 1 for t in future):
        return 1
    if any(t not in labels for t in future):
        return None
    if stop == episode_length and frame + FUTURE_OFFSETS[-1] >= stop:
        return None
    return 0


def run():
    source = BASE / "clean_regrasp_coverage.json"
    coverage = read(source)
    assert coverage["frame_stride"] == REPLAN
    assert all(sha(path) == value for path, value in coverage["source_sha256"].items())
    manifest = read(ROOT / "dataset_split_v3.json")
    dataset = ROOT / "phase1/assets" / manifest["repo_id"] / "data/chunk-000"
    by_episode = defaultdict(list)
    for event in coverage["events"]:
        by_episode[event["episode"]].append(event)
    samples, censored, parquets = [], Counter(), {}
    for episode, events in by_episode.items():
        path = dataset / f"episode_{episode:06d}.parquet"
        parquets[str(path)] = sha(path)
        table = pq.read_table(path, columns=["observation.state", "action"])
        state, action = (np.asarray(table[key].to_pylist()) for key in ("observation.state", "action"))
        assert state.shape == (len(action), 8) and np.isfinite(state).all()
        for event in events:
            labels = {row["frame"]: row["held"] for row in event["measured_windows"]}
            frame = event["first_empty"]
            assert labels[frame] == 0 and frame % REPLAN == 0 and frame >= 2 * REPLAN
            elapsed_close = frame - event["close_start"]
            assert elapsed_close >= 6 and (action[frame-elapsed_close:frame, 6] == 0).all()
            target = forecast_examples(event, labels, len(action))
            if target is None:
                censored[event["split"]] += 1
                continue
            features = replan_features(state, frame, elapsed_close)
            samples.append(dict(episode=episode, frame=frame, task=event["task"],
                                split=event["split"], target=target, history=[float(v) for v in features]))
    train = [row for row in samples if row["split"] == "train"]
    held = [row for row in samples if row["split"] == "validation"]
    assert not ({r["episode"] for r in train} & {r["episode"] for r in held})
    classes = [np.array([r["target"] for r in rows]) for rows in (train, held)]
    weights = Counter(row["episode"] for row in train)
    weight = np.array([1/weights[row["episode"]] for row in train])
    baselines = {}
    if all(set(y) == {0, 1} for y in classes):
        for name, indices in (("elapsed_close", [6]), ("aperture_and_close", [0, 6]), ("proprio_history", range(7))):
            x, val = (np.asarray([row["history"] for row in rows])[:, indices] for rows in (train, held))
            center = np.average(x, axis=0, weights=weight)
            scale = np.maximum(np.sqrt(np.average((x-center)**2, axis=0, weights=weight)), 1e-6)
            param = logistic((x-center)/scale, classes[0], weight)
            predicted = expit(((val-center)/scale) @ param[1:] + param[0])
            baselines[name] = dict(**metrics(classes[1], predicted), held_scores=predicted.tolist())
    result = dict(scope="one first-empty window per labeled close segment, original clean demonstrations",
                  labels="observed stable contact in the same closure at the next one or two replans",
                  future_offsets=list(FUTURE_OFFSETS), censored=dict(censored),
                  train_windows=len(train), held_windows=len(held), train_positive=int(classes[0].sum()),
                  held_positive=int(classes[1].sum()), train_episodes=len(weights),
                  held_episodes=len({r["episode"] for r in held}),
                  baselines=baselines, inputs=parquets, source_sha256=sha(source),
                  samples=train + held, policy_training_updates=0, new_rollouts=0)
    output = BASE / "clean_contact_forecast.json"
    if output.exists():
        assert read(output) == result
    else:
        write(output, result)
    print(output, {k: v for k, v in result.items() if k not in ("samples", "inputs", "baselines")},
          {k: v["roc_auc"] for k, v in baselines.items()}, flush=True)


if __name__ == "__main__":
    run()
