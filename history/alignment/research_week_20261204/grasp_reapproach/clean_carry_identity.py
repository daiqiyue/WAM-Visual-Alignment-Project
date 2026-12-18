"""Align gripper-centered features with clean carried-object identities."""

from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from ..camera_geometry_gate.qualify import read, sha, write
from ..heldout_reporting import grasp_alignment_readout as prior
from . import closed_contact_support as inventory


HERE = inventory.HERE
SUPPORT = HERE / "closed_contact_support_verified.json"
OUT = HERE / "clean_carry_identity"
LOCK = OUT / "lock.json"
ARMS = ("proprioception", "gripper_aligned_dinov2", "mispaired_image_control")
REGULARIZATION = .1
MAX_TRAIN_HELD_ALERT = .05
TRANSFER_GATE = dict(min_identity_gain=.05, min_held_recall=.90, min_wrong_role_rejection=.80)


def identity(name):
    return re.sub(r"_\d+$", "", name)


def freeze():
    base = read(SUPPORT)
    assert base["lock"] == sha(inventory.LOCK) and base["plus_training_inputs"] == base["model_updates"] == 0
    assert not base["eligible_carry_readout"]
    assert all(sha(Path(p)) == digest for p, digest in base["sources"].items())
    original = read(inventory.GRASP / "plan.json")
    files = [Path(__file__), HERE / "clean_carry_identity.md", HERE / "CLEAN_CARRY_IDENTITY_GPU.sbatch",
             HERE / "CLEAN_CARRY_IDENTITY_FIT.sbatch", SUPPORT, inventory.LOCK, Path(inventory.__file__),
             Path(prior.__file__), inventory.GRASP / "plan.json", HERE.parent / "grasp_offset_transfer/visual_fit.py",
             HERE.parent / "background_carry_correction/early_visual.py",
             inventory.ALIGN / "v142_projected_grasp/completed.json",
             inventory.ALIGN / "assets/facebook/dinov2-with-registers-base/config.json",
             inventory.ALIGN / "assets/facebook/dinov2-with-registers-base/model.safetensors"]
    files.extend(Path(p) for p in base["sources"])
    tasks = {}
    episode_counts = Counter()
    for p in base["sources"]:
        source = read(Path(p))
        task = source["task"]
        assert source["lock"] == sha(inventory.LOCK) and source["plus_training_inputs"] == 0
        spec = original["tasks"][str(task)]
        sources = {r["episode"]: r for r in spec["records"]}
        assert len(sources) == len(source["rows"])
        rows = []
        for episode in source["rows"]:
            identity_record = sources[episode["episode"]]
            assert all(episode[k] == identity_record[k] for k in ("raw_demo", "split", "episode"))
            episode_counts[episode["split"]] += 1
            # A single image cannot be supervised as two different held objects.
            by_tick = {}
            for point in episode["samples"]:
                if point["stage"] == "carry" and point["status"] == "held":
                    by_tick.setdefault(point["tick"], set()).add(identity(point["role"]))
            rows.extend(dict(episode=episode["episode"], split=episode["split"], tick=tick, identity=next(iter(names)))
                        for tick, names in sorted(by_tick.items()) if len(names) == 1)
        tasks[str(task)] = rows
    assert set(tasks) == {str(t) for t in range(10)}
    assert episode_counts == {"train": 308, "validation": 71}
    classes = sorted({r["identity"] for rows in tasks.values() for r in rows if r["split"] == "train"})
    assert {r["identity"] for rows in tasks.values() for r in rows if r["split"] == "validation"} <= set(classes)
    OUT.mkdir()
    write(LOCK, dict(sources={str(p): sha(p) for p in files}, tasks=tasks, classes=classes,
                     original_episode_counts=dict(episode_counts), regularization=REGULARIZATION,
                     percentile=MAX_TRAIN_HELD_ALERT, clean_transfer_gate=TRANSFER_GATE, plus_training_inputs=0))
    print("Frozen true clean carry identities", len(classes), dict(Counter(
        row["split"] for rows in tasks.values() for row in rows)), flush=True)


def checked():
    plan = read(LOCK)
    assert plan["plus_training_inputs"] == 0
    assert all(sha(Path(p)) == digest for p, digest in plan["sources"].items())
    return plan


def features(task):
    import h5py
    from ..background_carry_correction.early_visual import RetryRangeFile, visual_features
    from ..grasp_offset_transfer.visual_fit import Vision, load_calibration, setup, sha_frame

    allocation = setup()
    plan = checked()
    spec = read(inventory.GRASP / "plan.json")["tasks"][str(task)]
    assert "libero_10" in spec["url"].lower() and "libero-plus" not in spec["url"].lower()
    model = Vision()
    calibration = load_calibration()[task]
    final = OUT / f"GPU_{allocation['JobId']}_t{task}"
    final.mkdir()
    samples = plan["tasks"][str(task)]
    by_episode = {}
    for row in samples:
        by_episode.setdefault(row["episode"], []).append(row)
    proprio, visual, hashes, rows = [], [], [], []
    with RetryRangeFile(spec["url"], byte_limit=768 * 1024**2) as connection, h5py.File(connection, "r") as raw:
        for record in spec["records"]:
            selected = by_episode.get(record["episode"], [])
            if not selected:
                continue
            demo = raw["data"][record["raw_demo"]]
            all_actions = demo["actions"][:]
            from_receipt = inventory.ROOT / record["source_input"]
            assert sha(from_receipt) == record["source_input_sha256"]
            with np.load(from_receipt, allow_pickle=False) as proof:
                np.testing.assert_array_equal(all_actions[proof["raw_frames"]], proof["expert_actions"])
            actions = all_actions[1:]
            poses = np.c_[demo["obs/ee_states"][:-1], demo["obs/gripper_states"][:-1]]
            assert len(poses) == len(actions)
            for row in selected:
                assert row["split"] == record["split"]
                t = row["tick"]
                images = [np.ascontiguousarray(demo[f"obs/{key}"][t][::-1, ::-1])
                          for key in ("agentview_rgb", "eye_in_hand_rgb")]
                assert all(image.shape == (128, 128, 3) for image in images)
                descriptor = visual_features(model.grid(images), poses[t], np.zeros(3), calibration)
                proprio.append(np.r_[prior.causal_features(poses, actions, t), descriptor[224:231], descriptor[455:462]])
                visual.append(np.r_[descriptor[:224], descriptor[231:455]])
                hashes.append(sha_frame(np.stack(images), poses[t]))
                rows.append(row)
            print("CLEAN_CARRY_IDENTITY", task, record["episode"], len(selected), flush=True)
        downloaded = connection.downloaded
    assert rows == samples
    np.savez_compressed(final / "features.npz", proprioception=np.stack(proprio), aligned_image=np.stack(visual))
    write(final / "verified.json", dict(lock=sha(LOCK), task=task, features=sha(final / "features.npz"),
                                        rows=rows, rgb_poses=hashes, fetched_bytes=downloaded, plus_training_inputs=0))


def fit_model(x, y, w, classes):
    mean = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w))
    scale = np.where(scale < 1e-6, 1.0, scale)
    design = np.c_[(x - mean) / scale, np.ones(len(x))]
    idx = np.arange(len(x))

    def objective(flat):
        parameters = flat.reshape(design.shape[1], classes)
        logits = design @ parameters
        error = logsumexp(logits, axis=1) - logits[idx, y]
        p = softmax(logits, axis=1)
        p[idx, y] -= 1.0
        penalty = parameters.copy()
        penalty[-1] = 0
        loss = w @ error + .5 * REGULARIZATION * np.sum(penalty ** 2)
        gradient = design.T @ (w[:, None] * p) + REGULARIZATION * penalty
        return loss, gradient.ravel()

    fit = minimize(objective, np.zeros(design.shape[1] * classes), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=900, ftol=1e-10, gtol=1e-6))
    assert fit.success, fit.message
    return dict(mean=mean.tolist(), scale=scale.tolist(),
                parameters=fit.x.reshape(design.shape[1], classes).tolist(), n_iter=fit.nit)


def predict(head, x):
    x = np.atleast_2d(x)
    return softmax(np.c_[(x - head["mean"]) / head["scale"], np.ones(len(x))] @ head["parameters"], axis=1)


def mismatched(rows, indices):
    """Keep task appearance where possible while breaking carried-object identity."""
    result = indices.copy()
    rng = np.random.default_rng(61204)
    global_pool = {name: [j for j in indices if rows[j]["identity"] != name]
                   for name in {rows[i]["identity"] for i in indices}}
    local_pool = {(task, name): [j for j in pool if rows[j]["task"] == task]
                  for name, pool in global_pool.items() for task in range(10)}
    for i, ix in enumerate(indices):
        record = rows[ix]
        name, task = record["identity"], record["task"]
        within_task = [j for j in local_pool[task, name] if rows[j]["episode"] != record["episode"]]
        pool = within_task or global_pool[name]
        assert pool
        result[i] = rng.choice(pool)
    return result


def fit():
    plan = checked()
    rows, motions, images, receipts = [], [], [], {}
    for task in range(10):
        file, = OUT.glob(f"GPU_*_t{task}/verified.json")
        proof = read(file)
        assert proof["lock"] == sha(LOCK) and proof["task"] == task
        assert proof["rows"] == plan["tasks"][str(task)] and proof["plus_training_inputs"] == 0
        data = file.with_name("features.npz")
        assert sha(data) == proof["features"]
        receipts[str(file)] = sha(file)
        with np.load(data, allow_pickle=False) as arrays:
            motions.extend(arrays["proprioception"])
            images.extend(arrays["aligned_image"])
        rows.extend(dict(r, task=task) for r in proof["rows"])
    motions, images = np.asarray(motions), np.asarray(images)
    tr = np.flatnonzero([r["split"] == "train" for r in rows])
    val = np.flatnonzero([r["split"] == "validation" for r in rows])
    classes = {name: idx for idx, name in enumerate(plan["classes"])}
    target = np.asarray([classes[r["identity"]] for r in rows], dtype=int)
    train_episodes = {rows[i]["episode"] for i in tr}
    validation_episodes = {rows[i]["episode"] for i in val}
    assert not train_episodes & validation_episodes
    counts = Counter((target[i], rows[i]["episode"]) for i in tr)
    episode_counts = Counter(key[0] for key in counts)
    w = np.array([1 / (len(classes) * episode_counts[target[i]] * counts[target[i], rows[i]["episode"]]) for i in tr])
    perm = mismatched(rows, tr)
    by_task = {task: {rows[i]["identity"] for i in tr if rows[i]["task"] == task} for task in range(10)}
    wrong_queries = [(i, name) for i in val for name in sorted(by_task[rows[i]["task"]]) if name != rows[i]["identity"]]
    paired = np.c_[motions, images]
    models, scores, metrics = {}, {}, {}
    for arm in ARMS:
        x_train = (motions[tr] if arm == ARMS[0] else paired[tr] if arm == ARMS[1]
                   else np.c_[motions[tr], images[perm]])
        frozen = fit_model(x_train, target[tr], w, len(classes))
        models[arm] = frozen
        original = predict(frozen, motions if arm == ARMS[0] else paired)
        thresholds = {}
        for name, pos in classes.items():
            minima = {}
            for i in tr:
                if target[i] == pos:
                    ep = rows[i]["episode"]
                    minima[ep] = min(minima.get(ep, 1.0), original[i, pos])
            ordered = sorted(minima.values())
            thresholds[name] = float(ordered[int(plan["percentile"] * len(ordered))])
        score_true = original[val, target[val]]
        accepted = [score >= thresholds[rows[i]["identity"]] for i, score in zip(val, score_true, strict=True)]
        scores[arm] = dict(thresholds=thresholds, validation=original[val].tolist())
        metrics[arm] = dict(
            frame_accuracy=float((original[val].argmax(1) == target[val]).mean()),
            close_contact_recall=float(np.mean(accepted)),
            held_episodes_with_a_rejection=len({rows[i]["episode"] for i, okay in zip(val, accepted, strict=True) if not okay}),
            same_task_wrong_queries=len(wrong_queries),
            same_task_wrong_rejection=float(np.mean([original[i, classes[name]] < thresholds[name]
                                                     for i, name in wrong_queries])),
        )
    visual = metrics[ARMS[1]]
    gate = plan["clean_transfer_gate"]
    identity_gain = visual["frame_accuracy"] - max(metrics[a]["frame_accuracy"] for a in (ARMS[0], ARMS[2]))
    admit_transfer = (identity_gain >= gate["min_identity_gain"] and visual["close_contact_recall"] >= gate["min_held_recall"]
                      and visual["same_task_wrong_rejection"] >= gate["min_wrong_role_rejection"])
    write(OUT / "heads.json", dict(classes=classes, models=models, thresholds={a: s["thresholds"] for a, s in scores.items()}))
    write(OUT / "verified.json", dict(lock=sha(LOCK), training_frames=len(tr), validation_frames=len(val),
                                      train_episodes=len(train_episodes), validation_episodes=len(validation_episodes),
                                      sources=receipts, metrics=metrics, validation_predictions=scores,
                                      clean_transfer_eligible=admit_transfer, heads=sha(OUT / "heads.json"),
                                      plus_training_inputs=0, new_policy_rollouts=0))
    print("Original clean carry identity validation", metrics, "transfer eligible", admit_transfer, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "features", "fit"))
    parser.add_argument("task", nargs="?", type=int)
    args = parser.parse_args()
    if args.mode == "features":
        features(args.task)
    else:
        {"freeze": freeze, "fit": fit}[args.mode]()
