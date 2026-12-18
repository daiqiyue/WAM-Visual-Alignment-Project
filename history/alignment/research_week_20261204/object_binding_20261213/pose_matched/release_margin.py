"""Read frozen object-location heads at the clean pre-opening decision point."""
from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np

from continue_native import filehash, read, write
from gate import FEATURES, FIRST, FIT, SEEDS
from visual_fit_cpu import data


HERE = Path(__file__).resolve().parent
PANEL = HERE.parent / "contact_deadline"
ROOT = HERE.parents[3]
ARMS = ("world_location", "relative_location")
REGISTRATION = PANEL / "phase_visual_raw_lock.json"
GEOMETRY = PANEL / "lock.json"
MOTION = PANEL / "clean_motion.json"


def original_openings(source):
    original = read(source)
    registration = read(REGISTRATION)
    assert original["plus_training_inputs"] == registration["plus_inputs"] == registration["protected_cases_read"] == 0
    releases = {}
    for record in original["cases"]["validation"].values():
        if record["task"] not in (0, 1) or tuple(record["goal"]) != FIRST:
            continue
        episode = record["episode"]
        assert record["release"] - record["frame"] - 1 == record["lead"]
        releases[episode] = min(releases.get(episode, record["release"]), record["release"])
        assert registration["cases"][str(episode)]["raw_demo"] == record["source_raw"]
    assert releases
    opening = {}
    inputs = {}
    for episode, index in releases.items():
        spec = registration["cases"][str(episode)]
        location = ROOT / spec["source_input"]
        inputs[str(location)] = filehash(location)
        assert spec["split"] == "validation" and inputs[str(location)] == spec["source_input_sha256"]
        with np.load(location, allow_pickle=False) as trace:
            commands = trace["expert_actions"]
            raw = trace["raw_frames"]
            assert 0 < index < len(raw) and np.all(np.diff(raw) > 0)
            assert commands[index - 1, 6] > 0 and commands[index, 6] < 0
            opening[episode] = int(raw[index])
    return opening, inputs


def locations(x, expected):
    import torch
    from torch import nn

    checkpoint = torch.load(FIT / "heads.pt", map_location="cpu", weights_only=True)
    predictions = {}
    for arm in ARMS:
        samples = []
        for index, seed in enumerate(SEEDS):
            saved = checkpoint[f"{seed}/{arm}"]
            assert saved["geometry_enabled"]
            mean, scale = saved["normalization"]
            values = torch.from_numpy(((x - mean.numpy()) / scale.numpy()).astype(np.float32))
            encoder = nn.Sequential(nn.Linear(x.shape[1], 96), nn.GELU())
            phase = nn.Linear(96, 2)
            geo = nn.Linear(96, 6)
            for module, key in ((encoder, "network"), (phase, "phase"), (geo, "location")):
                module.load_state_dict(saved[key])
            with torch.no_grad():
                hidden = encoder(values)
                np.testing.assert_allclose(phase(hidden).sigmoid().numpy(), expected[arm][index], atol=2e-7, rtol=1e-6)
                center, scale = saved["geometry_norm"]
                coords = (geo(hidden) * scale + center).numpy().reshape(-1, 2, 3)
            offset = coords[:, 0, :2] - coords[:, 1, :2] if arm == "world_location" else coords[:, 0, :2]
            assert np.isfinite(offset).all()
            samples.append(100 * offset)
        predictions[arm] = np.stack(samples)
    return predictions


def summarize(records):
    buckets = defaultdict(list)
    for row in records:
        for budget, values in row["budgets"].items():
            buckets[row["lead_bin"], budget].append(values)
    report = {}
    for (lead, budget), windows in sorted(buckets.items()):
        values_by_arm = {}
        for name in (*ARMS, "constant_inside"):
            values_by_arm[name] = dict(
                false_inside=sum(r["inside"][name] and r["margin_cm"] < 0 for r in windows),
                false_outside=sum(not r["inside"][name] and r["margin_cm"] >= 0 for r in windows),
            )
        summary = dict(episodes=len(windows), true_inside=sum(r["margin_cm"] >= 0 for r in windows),
                       truth_margins_cm=[r["margin_cm"] for r in windows], decisions=values_by_arm)
        if budget == "0":
            selected = [r for r in records if r["lead_bin"] == lead]
            summary["relative_xy_error_cm"] = {
                name: float(np.mean([r["error_cm"][name] for r in selected]))
                for name in (*ARMS, "constant_inside")
            }
            summary["mean_radial_absolute_error_cm"] = {
                name: float(np.mean([abs(r["radial_cm"][name] - r["radial_cm"]["truth"]) for r in selected]))
                for name in (*ARMS, "constant_inside")
            }
        report[f"{lead}/budget_{budget}"] = summary
    return report


def run(sources, output):
    import torch

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    torch.set_num_threads(2)
    lock = read(sources)
    assert all(filehash(path) == sha for path, sha in lock["sources"].items())
    verified = read(FIT / "verified.json")
    assert filehash(FIT / "heads.pt") == verified["heads"]
    opening, original_hashes = original_openings(Path(lock["opening_source"]))

    rows, train, pose, visual, _, xyz = data(FEATURES)
    val = [r for r in rows if r["split"] == "validation"]
    assert len(val) == sum(~train) == 1931
    with np.load(FIT / "predictions.npz", allow_pickle=False) as expected:
        estimates = locations(np.c_[pose[~train], visual[~train]], expected)
    truth = 100 * (xyz[~train, 0, :2] - xyz[~train, 1, :2])

    bands = read(Path(lock["release_reference"]))
    geometry = read(GEOMETRY)["targets"]
    assert bands["plus_training_inputs"] == 0
    commands = read(MOTION)
    assert commands["fit_task_is_excluded"] and commands["plus_inputs"] == 0
    alpha = {row["task"]: row["coefficient_m_per_unit"] for row in commands["comparisons"] if row["horizon"] == 8}
    cap = read(PANEL / "deadline_label_support.json")["max_residual_norm"]
    sampled = {}
    for i, row in enumerate(val):
        if row["episode"] in opening and tuple(row["role"]) == FIRST:
            assert row["frame"] == row["raw"]
            lead = opening[row["episode"]] - row["raw"] - 1
            if 1 <= lead <= 32:
                bin_name = "01-16" if lead <= 16 else "17-32"
                key = (row["episode"], bin_name)
                if key not in sampled or lead < sampled[key][0]:
                    sampled[key] = (lead, i)

    records = []
    for (episode, bin_name), (lead, i) in sorted(sampled.items()):
        task = val[i]["task"]
        settings = bands["tasks"][str(task)]
        target = 100 * np.array(settings["nominal_relative_m"][:2])
        np.testing.assert_array_equal(target, 100 * np.array(geometry[str((4, 6)[task])]["mug_offset"][:2]))
        radius = 100 * settings["release_xy_p90_m"]
        per_seed = {arm: estimates[arm][:, i] for arm in ARMS}
        values = dict(truth=truth[i], constant_inside=target, **{a: p.mean(axis=0) for a, p in per_seed.items()})
        radial = {name: float(np.linalg.norm(pos - target)) for name, pos in values.items()}
        errors = {name: float(np.linalg.norm(pos - truth[i])) for name, pos in values.items() if name != "truth"}
        evaluated = {}
        for budget in (0, 2):
            if lead >= budget:
                threshold = radius + 100 * alpha[task] * cap * budget
                evaluated[str(budget)] = dict(threshold_cm=threshold, margin_cm=threshold - radial["truth"],
                                              inside={name: point <= threshold for name, point in radial.items()})
        records.append(dict(episode=episode, task=task, frame=val[i]["raw"], opening=opening[episode], lead=lead,
                            lead_bin=bin_name, relative_cm={name: p.tolist() for name, p in values.items()},
                            per_seed_relative_cm={name: p.tolist() for name, p in per_seed.items()},
                            radial_cm=radial, error_cm=errors, budgets=evaluated))
    assert records
    summary = summarize(records)
    report = dict(lock=filehash(sources), eligible_openings=opening, original_input_hashes=original_hashes,
                  arms=ARMS, seeds=SEEDS, metrics=summary, cases=records, model_updates=0, protected_cases_read=0)
    write(output, report)
    for name, value in summary.items():
        print(name, {key: item for key, item in value.items() if key != "truth_margins_cm"}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.lock, args.output)
