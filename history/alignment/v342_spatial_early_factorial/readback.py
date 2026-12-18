"""Pair four 750-update spatial checkpoints against the exact native replay."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
ALIGNMENT = BASE.parent
STAGE = 10750
NATIVE = ALIGNMENT / "v336_spatial_matched_750/GPU_7233434"
ARMS = {
    "v2": ("v331_current_spatial_edges", "7233041", "dinov2"),
    "v3": ("v333_dinov3_spatial_edges", "7233232", "dinov3"),
    "v2_cap": ("v335_spatial_video_gradient_cap", "7233342", "dinov2"),
    "v3_cap": ("v338_dinov3_spatial_gradient_cap", "7233490", "dinov3"),
}
IDENTITY = ("index", "key", "episode")
ACTION = ("mae", "first_four")
METRICS = (*ACTION, "spatial", "external", "wrist")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def verify_hashes(hashes):
    assert all(sha(path) == expected for path, expected in hashes.items())


def episode_metrics(rows):
    assert len(rows) == 142 and len({row["key"] for row in rows}) == len(rows)
    by_episode = defaultdict(list)
    spreads = []
    for row in rows:
        readers = np.asarray(row["per_reader_view"])
        assert readers.shape == (8, 2) and np.isfinite(readers).all()
        assert np.isclose(readers.mean(), row["spatial"], rtol=1e-6)
        by_episode[row["episode"]].append([row[k] for k in (*ACTION, "spatial")] + readers.mean(axis=0).tolist())
        spreads.append(np.ptp(readers, axis=0))
    assert len(by_episode) == 71 and all(len(rows) == 2 for rows in by_episode.values())
    table = np.array([np.mean(observations, axis=0) for observations in by_episode.values()])
    assert np.isfinite(table).all()
    return table, np.max(spreads, axis=0).tolist()


def interval(delta, draws):
    return np.quantile(delta[draws].mean(axis=1), [0.025, 0.975], axis=0).T.tolist()


def run():
    completion = NATIVE / "completed.json"
    native_proof = read(completion)
    assert native_proof["actual_updates"] == 750 and native_proof["restore_exact"]
    assert native_proof["train_only"] and native_proof["all_archived_action_video_losses_bitwise"]
    assert native_proof["teacher_used_only_in_validation"]
    verify_hashes(native_proof["sources"])
    refs = {teacher: read(NATIVE / f"validation_{teacher}.json") for teacher in ("dinov2", "dinov3")}
    canonical = [tuple(row[k] for k in IDENTITY) for row in refs["dinov2"]]
    assert [[r[k] for k in ACTION] for r in refs["dinov2"]] == [[r[k] for k in ACTION] for r in refs["dinov3"]]
    sources = dict(native_proof["sources"])
    sources.update({str(f): sha(f) for f in (completion, Path(__file__))})
    schedules = []
    draws = np.random.default_rng(331).integers(71, size=(10000, 71))
    action_tables = {}
    results = {}
    for arm, (directory, job, teacher) in ARMS.items():
        base = ALIGNMENT / directory
        verified = base / f"verified_stage_{STAGE}.json"
        stage = read(verified)
        plan_path = base / "plan.json"
        plan = read(plan_path)
        schedules.append((plan["schedule"], plan["validation_indices"], plan["checkpoint"], plan["protocol"]))
        assert stage["plan"] == plan["identity_sha256"] and stage["job"] == job
        assert stage["confirmed_updates"] == 750 and stage["unique_train_episodes"] == 308
        assert stage["not_a_rollout"] and stage["model_fit_original_clean_only"]
        candidate = base / f"GPU_{job}_full/validation_{STAGE}.json"
        assert sha(candidate) == stage["evidence"][str(candidate)]
        verify_hashes(stage["evidence"])
        scores = read(candidate)
        reference = refs[teacher]
        for rows in (scores, reference):
            assert [tuple(r[k] for k in IDENTITY) for r in rows] == canonical
        current, spread = episode_metrics(scores)
        original, _ = episode_metrics(reference)
        limits = interval(current - original, draws)
        action_tables[arm] = current[:, :len(ACTION)]
        results[arm] = {
            "teacher": teacher,
            "within_same_teacher_and_budget": {
                key: {"candidate": current[:, i].mean(), "native": original[:, i].mean(),
                      "relative_change_pct": 100 * (current[:, i].mean() / original[:, i].mean() - 1),
                      "paired_episode_delta95": limits[i]}
                for i, key in enumerate(METRICS)
            },
            "maximum_loss_spread_across_eight_readers_external_wrist": spread,
        }
        sources.update({str(f): sha(f) for f in (verified, candidate, plan_path)})
    assert all(schedule == schedules[0] for schedule in schedules)
    interaction = (action_tables["v3_cap"] - action_tables["v3"]
                   - action_tables["v2_cap"] + action_tables["v2"])
    destination = BASE / "verified.json"
    result = {
        "clean_validation_windows": len(canonical),
        "clean_validation_episodes": 71,
        "training_episodes_per_arm": 308,
        "added_updates_per_arm": 750,
        "new_updates_and_rollouts_for_this_analysis": 0,
        "arms": results,
        "action_interaction_dinov3_minus_dinov2_cap_effect": {
            key: {"mean": interaction[:, i].mean(), "paired_episode_delta95": bounds}
            for i, (key, bounds) in enumerate(zip(ACTION, interval(interaction, draws), strict=True))
        },
        "sources": sources,
    }
    with destination.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    run()
