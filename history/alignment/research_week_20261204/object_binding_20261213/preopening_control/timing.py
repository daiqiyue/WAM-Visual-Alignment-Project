"""Audit the native-packet clock on registered clean expert commands."""

from collections import Counter
from pathlib import Path

import numpy as np

from continue_native import filehash, read, write
from gate import FIRST
from packet import STRIDE, FirstOpening


HERE = Path(__file__).resolve().parent


def first_candidate(commands):
    history = FirstOpening()
    for start in range(0, len(commands), STRIDE):
        packet = commands[start:start + STRIDE, 6]
        opening = history.candidate(packet)
        if opening is not None:
            return start, start + opening
        for command in packet:
            history.execute(int(command))
    return None, None


def audit():
    motion = read(HERE.parent / "contact_deadline/clean_motion.json")
    assert motion["just_original_clean_training_episodes"] and motion["plus_inputs"] == 0
    data = {Path(k): sha for k, sha in motion["sources"].items()}
    assert all(filehash(path) == sha for path, sha in data.items())
    key, = (p for p in data if p.name == "input_lock.json")
    clean = read(key)
    assert clean["plus_training_inputs"] == 0
    registration_path = HERE.parent / "contact_deadline/phase_visual_raw_lock.json"
    registered = read(registration_path)
    assert registered["plus_inputs"] == registered["protected_cases_read"] == 0
    episodes = {}
    for row in clean["cases"]["validation"].values():
        if row["task"] in (0, 1) and tuple(row["goal"]) == FIRST:
            group = row["task"], row["episode"]
            spec = registered["cases"][str(row["episode"])]
            assert spec["split"] == "validation" and spec["raw_demo"] == row["source_raw"]
            assert spec["task"] == row["task"] and row.get("release") is not None
            episodes[group] = min(episodes.get(group, row["release"]), row["release"])
    rows = []
    for (task, episode), reference in sorted(episodes.items()):
        spec = registered["cases"][str(episode)]
        path = HERE.parents[3] / spec["source_input"]
        assert filehash(path) == spec["source_input_sha256"]
        with np.load(path, allow_pickle=False) as stored:
            actions = stored["expert_actions"]
            assert np.isfinite(actions).all() and set(actions[:, 6]) <= {-1, 1}
            assert 0 < reference < len(actions) and actions[reference, 6] == -1
            start, selected = first_candidate(actions)
            actual = dict(task=task, episode=episode, registered_opening=reference,
                          registered_open_command=float(actions[reference, 6]), selected=selected,
                          packet_step=start, commands_to_opening=None if selected is None else selected - start,
                          difference=None if selected is None else selected - reference,
                          source_sha256=spec["source_input_sha256"])
            rows.append(actual)
    assert len(rows) == len(episodes)
    lead = Counter(r["commands_to_opening"] for r in rows)
    result = dict(only_original_clean=True, protected_cases_read=0, rows=rows, registration_sha256=filehash(registration_path),
                  known_opening_exact=sum(r["difference"] == 0 for r in rows),
                  eligible_positive_budget=sum(r["commands_to_opening"] not in (None, 0) for r in rows),
                  budget_histogram={str(k): v for k, v in lead.items()})
    write(HERE / "clean_timing.json", result)
    print(result)


if __name__ == "__main__":
    audit()
