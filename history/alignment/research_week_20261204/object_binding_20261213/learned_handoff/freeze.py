"""Bind the calibration and the exposed cohort before opening any new score."""
from argparse import ArgumentParser
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from continue_native import filehash, read, write
from gate import ARMS, FEATURES, FIRST, FIT, HERE, ROOT, SECOND, SOURCE, threshold_for_negative_rate
from restart_registry import SOURCE_ARCHIVE


def freeze():
    old = read(SOURCE / "lock.json")
    runtime = read(SOURCE / "native_panel/slot_0.json")
    known = read(SOURCE / "restart_registry.json")
    record = read(FIT / "verified.json")
    independent = read(FIT / "independent.json")
    feature = read(FEATURES / "verified.json")
    clean = read(SOURCE / "phase_visual_raw_lock.json")
    assert record["protected_cases_read"] == clean["protected_cases_read"] == old["protected_cases_read"] == 0
    assert independent["fitting_receipt"] == filehash(FIT / "verified.json")
    assert independent["maximum_abs_prediction_error"] == 0 and independent["verified_heads"] == 12
    assert record["predictions"] == filehash(FIT / "predictions.npz")
    assert record["heads"] == filehash(FIT / "heads.pt")
    assert record["feature_sha256"] == filehash(FEATURES / "verified.json") and not feature["plus_inputs"]
    assert filehash(SOURCE_ARCHIVE) == runtime["archive_sha256"] == old["archive_sha256"]
    files = [Path(__file__), HERE / "protocol.md", HERE / "gate.py", HERE / "run.py",
             HERE / "probe.sbatch", SOURCE / "lock.json",
             SOURCE / "native_panel/slot_0.json", SOURCE / "native_panel/verified.csv", SOURCE / "restart_registry.json",
             SOURCE / "phase_visual_raw_lock.json", ROOT / "dataset_split_v3.json", FEATURES / "verified.json",
             FIT / "independent.json", FIT / "verified.json", FIT / "heads.pt", FIT / "predictions.npz",
             ROOT / "alignment/expanded_plus/environment.py",
             ROOT / "alignment/v149_background_contact_replay/replay.py"]
    teacher = Path(clean["teacher"])
    for name in ("model.safetensors", "config.json", "preprocessor_config.json"):
        p = teacher / name
        assert filehash(p) == clean["files"][str(p)]
        files.append(p)
    validation, roles = [], set()
    for task in range(10):
        info = feature["raw_records"][str(task)]
        label = Path(info["labels"])
        assert filehash(label) == info["labels_sha256"]
        files.append(label)
        for row in read(label)["rows"]:
            entry = clean["cases"][str(row["episode"])]
            assert row["task"] == entry["task"] == task
            if entry["split"] == "train":
                roles.add(tuple(row["role"]))
            else:
                validation.append(row)
    assert len(validation) == 1931 and len({r["episode"] for r in validation}) == 70
    chosen = [idx for idx, row in enumerate(validation)
              if row["task"] in SECOND and tuple(row["role"]) == FIRST]
    eps = [validation[i]["episode"] for i in chosen]
    y = np.array([validation[i]["detached"] for i in chosen])
    weights = np.array([1 / Counter(eps)[e] for e in eps])
    neg_eps = list(np.array(eps)[~y])
    negative_counts = Counter(neg_eps)
    negative_weights = [1 / negative_counts[e] for e in neg_eps]
    thresholds, parity = {}, []
    with np.load(FIT / "predictions.npz", allow_pickle=False) as scores:
        ensemble = {a: scores[a].mean(axis=0) for a in ARMS}
        for arm in ARMS:
            p = ensemble[arm][chosen, 1].astype(np.float64)
            value = threshold_for_negative_rate(p[~y], neg_eps)
            guess = p >= value
            thresholds[arm] = dict(threshold=value, brier=float(np.average((p-y)**2, weights=weights)),
                                   negative_rate=float(np.average(guess[~y], weights=negative_weights)),
                                   positive_rate=float(np.average(guess[y], weights=weights[y])))
            assert thresholds[arm]["negative_rate"] <= 0.05
        for task in SECOND:
            idx = [i for i in chosen if validation[i]["task"] == task]
            inputs = feature["raw_records"][str(task)]
            files.append(Path(inputs["images"]))
            seen = set()
            for i in reversed(idx):
                point = validation[i]
                if point["episode"] in seen:
                    continue
                seen.add(point["episode"])
                parity.append(dict(task=task, episode=point["episode"], frame=point["frame"], pose=point["pose"],
                                   images=inputs["images"], probs={a:ensemble[a][i].tolist() for a in ARMS}))
                if len(seen) == 4:
                    break

    tasks = {e["task_index"]:e["instruction"] for e in read(ROOT/"dataset_split_v3.json")["episodes"]}
    task_map = {4:0, 6:1}
    cases = {}
    all_items = {v["case"]["case_id"]:v for group in old["cases"] for v in group}
    registry = {r["case"]:r for r in known["cases"]}
    with (SOURCE/"native_panel/verified.csv").open(newline="") as fh:
        for row in csv.DictReader(fh):
            cid = row["case"]
            item = all_items[cid]
            case = item["case"]
            t = task_map[case["task_index"]]
            assert case["task"].endswith(tasks[t].replace(" ", "_")) and case["category"] == row["category"]
            cases[cid] = dict(item=item, role_task=t, registry=registry[cid])
    counts = Counter((x["item"]["case"]["task_index"],x["item"]["case"]["category"]) for x in cases.values())
    assert len(cases) == 56 and len(counts) == 14 and set(counts.values()) == {4}
    order = [[] for _ in range(4)]
    for task, category in sorted(counts):
        vals = sorted(cid for cid, spec in cases.items() if
                      (spec["item"]["case"]["task_index"], spec["item"]["case"]["category"]) == (task, category))
        for slot, cid in enumerate(vals):
            order[slot].append(cid)
    pilot = [c for c in order[0] if cases[c]["item"]["case"]["category"] in ("Clean","Background Textures")]
    assert len(pilot) == 4 and len(parity) == 8
    write(HERE/"locked.json", dict(sources={str(p):filehash(p) for p in files}, roles=sorted(roles),
                                  teacher=str(teacher), thresholds=thresholds, parity=parity, case_groups=order,
                                  pilot=pilot,cases=cases,archive_sha256=old["archive_sha256"],checkpoint=runtime["checkpoint"],
                                  point=runtime["point"],training_plan=runtime["training_plan"],
                                  validation_episodes=len(set(eps)), validation_rows=len(eps), protected_cases_read=0))
    print("Calibration on original clean independent episodes", len(set(eps)),len(eps),thresholds)
    print("Pilot",pilot)


if __name__ == "__main__":
    ArgumentParser(description=__doc__).parse_args()
    freeze()
