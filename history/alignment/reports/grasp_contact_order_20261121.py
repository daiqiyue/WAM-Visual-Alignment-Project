"""Read already-verified physics trajectories for shared background failures."""

from collections import Counter
import json
from math import dist
from pathlib import Path

from v33.common import ROOT, now, sha, write


BASE = Path(__file__).resolve().parent
REPLAY = ROOT / "alignment/v208_query_free_background_mechanics"
COHORT = BASE / "native784_shared_failures_6arms_20261121.json"
ARMS = ("native", "query_free")
RUN_LENGTH = 3
MOVE = .02


def read(path):
    return json.loads(path.read_bytes())


def first(flags):
    return next((i for i, value in enumerate(flags) if value), None)


def sustained(flags):
    count = 0
    for i, value in enumerate(flags):
        count = count + 1 if value else 0
        if count == RUN_LENGTH:
            return i + 1 - RUN_LENGTH
    return None


def interpret(trace, reference, telemetry):
    assert trace["columns"] == ["close_command", "contact_bits_left1_right2", "body_xyz_metres", "goal_predicates"]
    names, samples = trace["subjects"], trace["samples"]
    assert trace["goals"] == telemetry["goals"] and trace["subject_bodies"] == telemetry["subject_bodies"]
    assert samples[0][0] is None and samples[0][2] == telemetry["initial_subject_xyz"]
    movable = [name for name, flag in zip(names, trace["movable"], strict=True) if flag]
    assert reference in movable
    subjects = {}
    for j, name in enumerate(names):
        points = [step[2][j] for step in samples]
        contact = [step[1][j] for step in samples]
        moving = [dist(point, points[0]) >= MOVE for point in points]
        close = [bool(step[0]) and c == 3 for step, c in zip(samples, contact, strict=True)]
        assert all(c in (0, 1, 2, 3) for c in contact)
        metrics = dict(touch=first(contact), bilateral=first(c == 3 for c in contact),
                       sustained_bilateral_during_close=sustained(close), moves=first(moving))
        old = telemetry["subjects"][name]
        assert metrics["touch"] == old["first_finger_contact"]
        assert metrics["bilateral"] == old["first_bilateral_contact"]
        assert metrics["moves"] == old["movement_over_2cm"]
        subjects[name] = metrics
    a = subjects[reference]
    others = [subjects[name] for name in movable if name != reference]
    if a["moves"] is not None:
        stage = "reference_moves"
    elif a["sustained_bilateral_during_close"] is not None:
        stage = "sustained_bilateral_without_reference_move"
    elif a["touch"] is not None:
        stage = "reference_touched_without_sustained_grasp_or_move"
    elif any(x["touch"] is not None for x in others):
        stage = "other_movable_touched_reference_untouched"
    else:
        stage = "no_tracked_movable_touched"
    return dict(reference=reference, stage=stage, subjects=subjects, has_other_movable=bool(others),
                other_moves_before_reference=any(x["moves"] is not None and (a["moves"] is None or x["moves"] < a["moves"]) for x in others),
                tracked_movable=movable)


def run():
    assert sustained([False, True, True, False, True, True, True, True]) == 4
    assert sustained([False, True, True]) is None
    source = REPLAY / "verified_mechanics.json"
    original, population = read(source), read(COHORT)
    assert original["old_direct_scores_reused"] and original["training_updates"] == original["new_scored_rollouts"] == 0
    assert all(sha(Path(p)) == h for p, h in original["source_sha256"].items())
    trials = {case["case"]: case for case in original["rows"]}
    rows, sources, file_cache = [], {str(source): sha(source), str(COHORT): sha(COHORT)}, {}
    for part in (0, 1):
        path = REPLAY / f"part{part}" / "verified.json"
        accepted = read(path)
        root = path.parent / f"GPU_{accepted['job']}"
        ledger_path = root / "completed.json"
        ledger = read(ledger_path)
        assert sha(ledger_path) == accepted["receipt_sha256"] and ledger["replayed_archived_commands_only"]
        sources.update({str(path): sha(path), str(ledger_path): sha(ledger_path)})

        def trace(arm, case):
            key = (root, arm, case)
            if key not in file_cache:
                receipt = root / arm / case / "completed.json"
                assert sha(receipt) == ledger["hashes"][f"{arm}/{case}"]
                entry = read(receipt)
                trail = receipt.with_name("contact_trace.json")
                assert entry["exact_start"] and entry["exact_termination"] and sha(trail) == entry["hash_sources"][trail.name]
                original = accepted["results"][arm]["results"][case]
                assert entry["steps"] == original["steps"] and entry["success"] == original["success"]
                evidence = read(trail)
                assert len(evidence["samples"]) == entry["steps"] + 1
                file_cache[key] = (evidence, original)
            return file_cache[key]

        for case, clean in accepted["paired_clean"].items():
            reference = trials[case]["first_moved_object_in_clean_reference"]
            metrics = {}
            for arm in ARMS:
                a, t = trace(arm, case)
                b, u = trace(arm, clean)
                assert a["samples"][0][2:] == b["samples"][0][2:]
                assert t["success"] == trials[case][arm]["background"]["success"]
                metrics[arm] = dict(success=t["success"],
                                    background=interpret(a, reference, t["telemetry"]) if reference else None,
                                    clean=interpret(b, reference, u["telemetry"]) if reference else None)
            rows.append(dict(case=case, clean_case=clean, **metrics))
    background = {r["case_id"]: r for r in population["rows"] if r["category"] == "Background Textures"}
    assert len(rows) == len(background) == 40
    for r in rows:
        outcomes = background[r["case"]]["outcomes"]
        assert r["query_free"]["success"] == outcomes["v184"]
        r["all_six_failed"] = not any(outcomes.values())

    reports = {}
    for label, subset in (("all_six_failed", [r for r in rows if r["all_six_failed"]]), ("all_bg", rows)):
        reports[label] = {}
        for arm in ARMS:
            selected = [r[arm]["background"] for r in subset if r[arm]["background"] is not None]
            reports[label][arm] = dict(cases=len(subset), defined_reference=len(selected),
                                      stages=dict(Counter(r["stage"] for r in selected)),
                                      other_movable_moved_first=sum(r["other_moves_before_reference"] for r in selected),
                                      cases_with_multiple_movable=sum(r["has_other_movable"] for r in selected))
    target = BASE / "shared_failure_grasp_stages_6arms_20261121.json"
    result = dict(utc=now(), scope="archived exact playback on already exposed development; query_free is v184, native is the original 10k baseline",
                  sustained_samples=RUN_LENGTH, movement_threshold_metres=MOVE, rows=rows, metrics=reports,
                  unique_archived_trajectories_read=len(file_cache), new_scored_rollouts=0, new_training_updates=0,
                  source_sha256=sources)
    if not target.exists():
        write(target, result)
    print(target, reports, flush=True)


if __name__ == "__main__":
    run()
