"""Recover fixed work-surface labels omitted from six original clean task arenas."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

from v33.common import ROOT, digest, now, sha, write


BASE = Path(__file__).resolve().parent
PLAN = BASE / "plan.json"
LABEL_CODE = BASE.parent / "v217_visual_proprio_reliability"
PARENT = LABEL_CODE / "static_context/population"
ARENAS = {
    "living_room_tabletop": ("living_room_table_col", "living_room_table_vis"),
    "study": ("study_table", "desk_vis"),
}


def read(path):
    return json.loads(Path(path).read_bytes())


def work_mesh_ids(model):
    from mujoco import mjtGeom

    wanted = set(ARENAS.values())
    additions = []
    for geom in range(model.ngeom):
        if model.geom_type[geom] != int(mjtGeom.mjGEOM_MESH) or model.geom_group[geom] != 1:
            continue
        body = model.geom_bodyid[geom]
        name = (model.body_id2name(body), model.mesh_id2name(model.geom_dataid[geom]))
        if name in wanted:
            assert model.geom_contype[geom] == model.geom_conaffinity[geom] == 0
            additions.append(geom)
    assert len(additions) == 1, (model.body_names, model.mesh_names)
    return additions


def check_xml():
    root = ROOT / "phase1/vendor/LIBERO/libero/libero/assets/scenes"
    files = []
    for arena, (body, mesh) in ARENAS.items():
        path = root / f"libero_{arena}_base_style.xml"
        scene = ElementTree.parse(path)
        hit, = scene.findall(f".//body[@name='{body}']/geom[@mesh='{mesh}']")
        assert hit.get("type") == "mesh" and hit.get("group") == "1"
        assert hit.get("contype") == hit.get("conaffinity") == "0"
        files.append(path)
    return files


def freeze():
    original = read(PARENT / "plan.json")
    old = PARENT / "support_manifest.json"
    support = read(old)
    assert support["plan"] == original["identity_sha256"] and support["original_clean_only"]
    assert all(sha(path) == checksum for path, checksum in support["source_sha256"].items())
    covered = {int(task) for task in support["population"]["train"]["tasks"]}
    tasks = [row for row in original["tasks"] if row["task"] not in covered]
    assert len(tasks) == 6 and Counter(row["bddl"].split("_SCENE")[0] for row in tasks) == {"LIVING_ROOM": 5, "STUDY": 1}
    splits = Counter(case["replay"]["split"] for row in tasks for case in row["cases"])
    sources = [Path(__file__), BASE / "LABEL_GPU.sbatch", BASE / "AUDIT_CPU.sbatch",
               LABEL_CODE / "static_context_labels.py", LABEL_CODE / "static_context_screen.py",
               LABEL_CODE / "static_work_surface_screen.py", PARENT / "plan.json", old, *check_xml()]
    report = dict(utc=now(), tasks=tasks, parent=original["identity_sha256"], parent_support=str(old),
                  source_splits=dict(splits), sources={str(path): sha(path) for path in sources},
                  original_clean_only=True, writable_team_data_bytes=0, policy_updates=0, new_policy_rollouts=0)
    report["identity_sha256"] = digest(report)
    assert not PLAN.exists()
    write(PLAN, report)
    print("CLEAN_SURFACE_FROZEN", report["identity_sha256"], report["source_splits"], flush=True)


def replay():
    from v217_visual_proprio_reliability import static_context_labels as labels

    original = labels.ids

    def surface_ids(model):
        groups = original(model)
        additions = work_mesh_ids(model)
        assert all(labels.fixed_body(model, model.geom_bodyid[geom]) for geom in additions)
        assert not set(additions) & (set(groups["work_surface"]) | set(groups["room"]))
        groups["work_surface"].extend(additions)
        return groups

    with patch.multiple(labels, BASE=BASE, PLAN=PLAN, ids=surface_ids):
        labels.replay()


def field_rows(receipts, parent, tasks):
    import numpy as np

    rows = {}
    for filename in receipts:
        manifest = read(filename)
        assert manifest["plan"] == parent and sha(manifest["grid"]) == manifest["grid_sha256"]
        assert manifest["synthetic_rgb_saved"] == manifest["new_rollouts"] == manifest["policy_updates"] == manifest["shared_writes"] == 0
        with np.load(manifest["grid"], allow_pickle=False) as file:
            grid = file["grid"]
        assert grid.shape == (len(manifest["rows"]), 2, 196) and grid.dtype == np.uint16
        for row, field in zip(manifest["rows"], grid, strict=True):
            if row["task"] in tasks:
                key = (row["episode"], row["frame"], row["view"])
                assert key not in rows
                rows[key] = row, field
    return rows


def counts(groups):
    return {split: dict(views=len(rows), episodes=len({r["episode"] for r in rows}),
                        windows=len({(r["episode"], r["frame"]) for r in rows}),
                        tasks=dict(sorted(Counter(str(r["task"]) for r in rows).items())),
                        cameras=dict(Counter(r["view"] for r in rows))) for split, rows in groups.items()}


def audit():
    import numpy as np

    from v217_visual_proprio_reliability import static_context_screen as screen
    from v217_visual_proprio_reliability.static_work_surface_screen import work_surface_masks

    with patch.multiple(screen, BASE=BASE, PLAN=PLAN, matched_masks=work_surface_masks):
        plan, eligible, coverage, sources, rejected = screen.label_readback()
    old = read(plan["parent_support"])
    sources.update(old["source_sha256"])
    assert all(sha(path) == h for path, h in sources.items())
    tasks = {row["task"] for row in plan["tasks"]}
    old_receipts = [path for path in old["source_sha256"] if Path(path).name == "completed.json"]
    assert len(old_receipts) == 2
    prior = field_rows(old_receipts, plan["parent"], tasks)
    revised_receipts = [path for path in sources if str(Path(path).parent.parent) == str(BASE)
                        and Path(path).name == "completed.json"]
    assert len(revised_receipts) == 2
    revised = field_rows(revised_receipts, plan["identity_sha256"], tasks)
    assert prior and revised and not any(np.any(field[1]) for _, field in prior.values())
    additions = {"train": [], "validation": []}
    room_disagreements = []
    for key in sorted(prior.keys() & revised.keys()):
        row, field = revised[key]
        old_row, old_field = prior[key]
        assert row == old_row
        if not np.array_equal(field[0], old_field[0]):
            room_disagreements.append(key)
            continue
        if key in eligible:
            _, (surface, control) = eligible[key]
            assert surface.sum() == control.sum() and not (surface & control).any()
            additions[row["split"]].append(dict(row, work_surface=np.flatnonzero(surface).tolist(),
                                               equal_size_control=np.flatnonzero(control).tolist()))
    combined = {split: old["eligible_masks"][split] + rows for split, rows in additions.items()}
    assert not {r["episode"] for r in combined["train"]} & {r["episode"] for r in combined["validation"]}
    report = dict(utc=now(), plan=plan["identity_sha256"], original_clean_only=True, eligible_masks=combined,
                  new_coverage=counts(additions), combined_coverage=counts(combined), label_coverage=coverage,
                  old_views_without_work_surface=len(prior), new_views=len(revised),
                  prior_only=sorted(prior.keys() - revised.keys()), revised_only=sorted(revised.keys() - prior.keys()),
                  nonmatching_room_excluded=room_disagreements, rejected=rejected,
                  source_sha256=sources, policy_updates=0, new_rollouts=0, shared_writes=0)
    report["identity_sha256"] = digest(report)
    dest = BASE / "verified.json"
    assert not dest.exists()
    write(dest, report)
    print("CLEAN_SURFACE_VERIFIED", report["new_coverage"], report["combined_coverage"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "replay", "audit"))
    stage = parser.parse_args().stage
    assert stage == "freeze" or os.environ.get("SLURM_JOB_ID")
    {"freeze": freeze, "replay": replay, "audit": audit}[stage]()
