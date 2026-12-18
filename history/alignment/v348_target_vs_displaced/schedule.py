"""Lock an identical clean auxiliary stream for the two region-weight choices."""

from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np

from v33.common import digest, now, sha, write
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges import train
from v338_dinov3_spatial_gradient_cap import experiment as capped
from v344_action_safe_spatial import experiment as projection
from v346_target_neighborhood_alignment import probe, regions
from v347_target_neighborhood_dinov3 import contrast


BASE = Path(__file__).resolve().parent
PLANS = BASE / "plans"
COVERAGE = BASE / "coverage.npz"
ARMS = ("target_neighborhood", "displaced_neighborhood")


def stream_by_episode(rows, task):
    groups = defaultdict(list)
    for row, mask in rows:
        groups[row["episode_index"]].append((row, mask))
    # Deterministic rotation over demonstrations before revisiting a trajectory.
    for group in groups.values():
        group.sort(key=lambda p: digest(["target_batch_within_demo", p[0]]))
    queue = deque((ep, deque(groups[ep])) for ep in sorted(groups, key=lambda ep: digest(["target_batch", task, ep])))
    # Refill once each different exact frame has been sampled.
    while True:
        if not queue:
            queue = deque((ep, deque(groups[ep])) for ep in sorted(groups, key=lambda ep: digest(["target_batch", task, ep])))
        ep, group = queue.popleft()
        yield group.popleft()
        if group:
            queue.append((ep, group))


def prepare():
    train.assert_training_allowed()
    assert not PLANS.exists() and not COVERAGE.exists()
    common = train.checked()
    existing = read(capped.PLAN)
    assert existing["checkpoint"] == common["checkpoint"] and existing["schedule"] == common["schedule"]
    assert existing["original_clean_only"] and existing["video_lora_max_aux_fraction"] == .25
    evidence = contrast.BASE / "teacher_contrast.json"
    measured = read(evidence)
    assert measured["matched_held_demos"] == 48 and measured["original_clean_only"]
    assert all(sha(path) == h for path, h in measured["source_sha256"].items())
    assert measured["paired_95pp"][0][1][0] > 0
    strength = contrast.V3_TRAIN / "weight.json"
    index, masks, sources = probe.load_masks()
    by_task = defaultdict(list)
    for (ep, frame), data in masks.items():
        meta = index[ep]
        if meta["split"] != "train" or not data.any(axis=1).all():
            continue
        patch_coverage = data.reshape(2, 14, 14)
        mass, overlap = regions.support(regions.weights(patch_coverage))
        if not (mass > 0).all() or not (overlap <= .25).all():
            continue
        task = meta["task_index"]
        record = dict(episode_index=ep, frame=frame, task_index=task, split="train")
        by_task[task].append((record, patch_coverage))
    assert set(by_task) == set(range(10))
    streams = {t: stream_by_episode(rows, t) for t, rows in by_task.items()}
    specs, coverage = [], []
    for i, main in enumerate(common["schedule"]):
        if i % 4 != 3:
            continue
        task = (i // 4) % 10
        window, area = next(streams[task])
        assert index[window["episode_index"]]["split"] == "train"
        specs.append(dict(index=main["index"], window=window, mask=len(coverage)))
        coverage.append(area)
    assert len(specs) == 1250 and set(Counter(x["window"]["task_index"] for x in specs).values()) == {125}
    assert len({s["window"]["episode_index"] for s in common["schedule"]}) == 308
    aux_episodes = len({s["window"]["episode_index"] for s in specs})
    assert aux_episodes >= 200
    np.savez_compressed(COVERAGE, coverage=np.stack(coverage))
    files = (Path(__file__), BASE / "experiment.py", BASE / "GPU.sbatch", BASE / "CPU.sbatch",
             COVERAGE, capped.PLAN, evidence, strength, Path(regions.__file__), Path(projection.__file__))
    sources.update({str(f): sha(f) for f in files})
    inputs = {**existing["sources"], **sources}
    model = {k: v for k, v in existing.items() if k not in ("identity_sha256", "utc", "sources", "intervention")}
    model.update(utc=now(), sources=inputs, nominal_calibration=read(strength),
                 auxiliary_stream=specs, auxiliary_unique_episodes=aux_episodes,
                 intervention="DINOv3 clean target or equal-weight displaced region on independent exact training frames",
                 shared_controls="same every-fourth update, auxiliary sample, teacher, optimizer and projected 25% video gradient")
    PLANS.mkdir()
    for arm in ARMS:
        p = dict(model, region=arm)
        p["identity_sha256"] = digest(p)
        write(PLANS / f"{arm}.json", p)
    print("LOCKED_REGIONAL_AUXILIARY_STREAM", len(specs), aux_episodes,
          len({(b["window"]["episode_index"], b["window"]["frame"]) for b in specs}), flush=True)
