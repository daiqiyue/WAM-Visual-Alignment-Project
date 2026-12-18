"""Bound handoff times using the gripper channel shared with the clean donor."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SCENE = HERE.parent / "scene_visual"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    lock = HERE / "experiment_lock.json"
    design = read(lock)
    cases = design["cases"]
    policy = read(HERE.parent / "clean_appearance_router/fresh_panel_lock.json")
    mapping = Path(policy["instruction_map"])
    assert digest(mapping) == policy["sources"][str(mapping)]
    tasks = read(mapping)["instruction_map"]
    bank, = SCENE.glob("bank_*/verified.json")
    donors, sources = {}, {str(mapping): digest(mapping)}
    for task in range(10):
        archive = bank.parent / f"task_{task}" / "library.npz"
        identity = read(archive.with_name("verified.json"))
        sources[str(archive)] = digest(archive)
        assert identity["bank"] == sources[str(archive)]
        with np.load(archive, allow_pickle=False) as items:
            donors[task] = {str(e): items[f"e{e}_cmd"][:, 6].copy() for e in identity["train_ids"]}
        assert all(np.isin(value, [-1, 1]).all() for value in donors[task].values())
    rows = []
    for cid, case in sorted(cases.items()):
        p = Path(case["reference"])
        source = read(p)
        path = p.with_name("actions.npy")
        assert digest(p) == design["sources"][str(p)]
        assert digest(path) == source["assets"]["actions.npy"]
        gripper = np.load(path, allow_pickle=False)[:, 6]
        assert len(gripper) == source["steps"]
        bank_task = tasks[source["first"]["instruction"]]
        compatible = {}
        for donor, actions in donors[bank_task].items():
            common = min(len(gripper), len(actions))
            if np.array_equal(gripper[:common], actions[:common]):
                compatible[donor] = len(actions)
        assert compatible, cid
        earliest, latest = min(compatible.values()), max(compatible.values())
        stage = ("proven_handoff" if latest < len(gripper)
                 else "no_handoff_possible" if earliest >= len(gripper)
                 else "ambiguous")
        rows.append(dict(case=cid, group=case["group"], bank_task=bank_task, registration_applied=case["applied"],
                         success=source["success"], stage=stage, earliest_handoff=earliest,
                         latest_handoff=latest, compatible_donors=compatible, actual_steps=len(gripper)))
    groups = {}
    for group in ("clean", "viewpoint"):
        for applied in (False, True):
            for success in (False, True):
                table = Counter(row["stage"] for row in rows
                                if (row["group"], row["registration_applied"], row["success"]) == (group, applied, success))
                if table:
                    groups[f"{group}/{applied}/{success}"] = dict(table)
    output = dict(lock=digest(lock), clean_bank_files=sources, rows=rows, groups=groups,
                  policy_actions=0, optimizer_updates=0, plus_training_inputs=0)
    with (HERE/"handoff_readback.json").open("x") as f:
        json.dump(output, f, indent=2)
    print(groups)


if __name__ == "__main__":
    main()
