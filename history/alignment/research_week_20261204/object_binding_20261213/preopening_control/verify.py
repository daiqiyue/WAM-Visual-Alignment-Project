"""Independently verify packet edits, matched starts and all reported outcomes."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from continue_native import filehash, write
from evaluate import COHORT, HERE, PLAN, SUPPORT
from gate import FIRST, MAX_STEPS
from packet import ARMS, MAX_RESIDUAL, STRIDE, FirstOpening, packet_edits
from restart_registry import command_digest, read


def validate_result(path, arm, plan, task, reference):
    record = read(path / f"{arm}.json")
    case_file = path / f"{arm}.npz"
    assert record["arm"] == arm and record["arrays_sha256"] == filehash(case_file)
    with np.load(case_file, allow_pickle=False) as arrays:
        actions, physical, base, sent = [arrays[k] for k in ("actions", "physical", "base", "sent")]
    steps = len(actions)
    assert 1 <= steps <= MAX_STEPS and steps == record["steps"]
    assert physical.shape == (steps + 1, 3) and np.isfinite(actions).all()
    assert (physical[:, 0] <= 3).all() and (physical[:, 1:] <= 1).all()
    assert bool(np.all(physical[-1, 1:])) == record["success"] == (record["reason"] == "goal")
    assert record["reason"] in ("goal", "step_limit", "simulator_done")
    if record["reason"] == "step_limit":
        assert steps == MAX_STEPS
    assert tuple(map(bool, physical[-1, 1:])) == (record["terminal_first"], record["terminal_second"])
    assert record["terminal_detached_first"] == bool(physical[-1, 1] and not physical[-1, 0])
    assert command_digest(actions) == record["action_sha256"]
    assert command_digest(physical) == record["physical_sha256"]
    assert base.shape == sent.shape == (len(record["packets"]), STRIDE, 7)
    assert np.isfinite(base).all() and np.isfinite(sent).all()
    assert set(np.unique(base[:, :, 6])) <= {-1, 1}
    np.testing.assert_array_equal(base[:, :, 2:], sent[:, :, 2:])
    np.testing.assert_array_equal(actions, sent.reshape(-1, 7)[:steps])
    assert (len(base) - 1) * STRIDE < steps <= len(base) * STRIDE
    reset = record["reset"]
    assert reset["counter"] == reset["reference_cache_entries_after"] == 0

    event = record["event"]
    history = FirstOpening()
    detected = None
    for index, (before, after, packet) in enumerate(zip(base, sent, record["packets"], strict=True)):
        offset = history.candidate(before[:, 6])
        start = index * STRIDE
        assert packet["step"] == start and packet["seed"] == 7 + index
        assert packet["base"] == command_digest(before) and packet["sent"] == command_digest(after)
        assert len(packet["obs"]) == 3 and all(len(value) == 64 for value in packet["obs"])
        if offset is None:
            np.testing.assert_array_equal(before, after)
        else:
            assert detected is None and event is not None
            detected = start + offset
            assert (event["packet_step"], event["offset"], event["observation"], event["closing_before_packet"]) == (
                start, offset, packet["obs"], history.closing_run)
            if offset:
                candidate, audit = packet_edits(before, offset, event["relative_xy_m"], reference["center_m"],
                                                reference["radius_m"], plan["motion"][str(task)], event["scores"])
                np.testing.assert_array_equal(candidate[arm], after)
                for key, value in audit.items():
                    if key in ("scores", "actual_command_delta"):
                        assert value == event[key]
                    else:
                        np.testing.assert_allclose(value, event[key], atol=1e-12, rtol=0)
                assert event["coordinate_changes"] == (not np.array_equal(candidate["coordinate"], before))
                assert event["margin_changes"] == (not np.array_equal(candidate["margin"], before))
                assert event["arms_same"] == np.array_equal(candidate["coordinate"], candidate["margin"])
                effective_change = np.clip(after[:offset, :2], -1, 1) - np.clip(before[:offset, :2], -1, 1)
                assert (np.linalg.norm(effective_change, axis=-1) <= MAX_RESIDUAL + 3e-7).all()
            else:
                np.testing.assert_array_equal(before, after)
                assert not event["coordinate_changes"] and not event["margin_changes"] and event["arms_same"]
        for command in actions[start:start+STRIDE, 6]:
            history.execute(command)
    assert (event is None) == (detected is None) == (record["opening"] is None)
    stable = None
    if detected is not None:
        opening = record["opening"]
        assert opening["scheduled"] == detected
        if detected < steps:
            assert opening["executed"] == detected and actions[detected, 6] == -1
            if steps >= detected + 24:
                window = physical[detected + 17:detected + 25]
                stable = bool(np.all(window[:, 0] == 0) and np.all(window[:, 1] == 1))
        else:
            assert opening["executed"] is None
    assert record["stable_mug_after_opening"] == stable
    if "scoring_geometry" in record:
        geo = record["scoring_geometry"]
        assert (geo is None) == (detected is None)
        if geo is not None:
            opening = record["opening"]["executed"]
            assert (opening is None) == (geo["before_opening"] is None)
            if opening is not None:
                assert geo["contact_bits_before_opening"] == physical[opening, 0]
            assert all(np.asarray(v).shape == (3,) and np.isfinite(v).all()
                       for v in (geo["packet_start"], geo["terminal"]))
            if geo["before_opening"] is not None:
                assert np.asarray(geo["before_opening"]).shape == (3,) and np.isfinite(geo["before_opening"]).all()
    return record, actions, filehash(path / f"{arm}.json")


def validate_case(folder, plan, cohort, references, pending=None):
    complete = read(folder / "complete.json") if pending is None else pending
    assert complete["lock"] == filehash(PLAN) and complete["protected_cases_read"] == 0
    assert complete["mode"] in ("pilot", "panel")
    if complete["mode"] == "panel":
        assert complete["transport"] == filehash(HERE / "panel_transport.json")
    case = complete["case"]
    entry = cohort["cases"][case]
    task = entry["role_task"]
    assert task == complete["role_task"] and case in plan[complete["mode"]]
    sources = complete["sources"]
    assert set(sources) == set(ARMS) and sources["native"] == "native"
    evaluated = {arm: validate_result(folder, arm, plan, task, references[task]) for arm in dict.fromkeys(sources.values())}
    assert all(r["case"] == case for r, _, _ in evaluated.values())
    baseline, native, _ = evaluated["native"]
    base_event = baseline["event"]
    for arm in ("coordinate", "margin"):
        if not base_event or not base_event[f"{arm}_changes"]:
            assert sources[arm] == "native"
        elif arm == "margin" and base_event["arms_same"]:
            assert sources[arm] == "coordinate"
        else:
            assert sources[arm] == arm
            outcome, actions, _ = evaluated[arm]
            start = base_event["packet_step"]
            steps = start // STRIDE
            assert outcome["event"] is not None and start == outcome["event"]["packet_step"]
            assert outcome["opening"]["prepacket_state"] == baseline["opening"]["prepacket_state"]
            np.testing.assert_array_equal(actions[:start], native[:start])
            assert outcome["packets"][:steps] == baseline["packets"][:steps]
            assert outcome["packets"][steps]["base"] == baseline["packets"][steps]["base"]
            assert outcome["packets"][steps]["obs"] == baseline["packets"][steps]["obs"]
    a = evaluated[sources["coordinate"]][1]
    b = evaluated[sources["margin"]][1]
    compared = min(len(a), len(b))
    changed = np.flatnonzero(np.any(a[:compared] != b[:compared], axis=1))
    first = int(changed[0]) if len(changed) else (compared if len(a) != len(b) else None)
    spec = entry["item"]["case"]
    center = np.asarray(references[task]["center_m"])
    radius = references[task]["radius_m"]
    geom = {}
    for arm, source in sources.items():
        measured = evaluated[source][0].get("scoring_geometry")
        if measured and measured["before_opening"] is not None:
            packet_offset, opening_offset = [100 * max(0, np.linalg.norm(np.asarray(measured[key])[:2] - center) - radius)
                                              for key in ("packet_start", "before_opening")]
            geom[arm] = dict(packet_excess_cm=packet_offset, opening_excess_cm=opening_offset,
                             contact_bits_at_opening=measured["contact_bits_before_opening"])
    return dict(case=case, task=task, category=spec["category"], physical_start=entry["registry"]["raw_start"],
                folder=str(folder.resolve()), source_hashes={arm: value[2] for arm, value in evaluated.items()},
                first_action_difference=first, event=base_event, physical_rollouts=len(evaluated), sources=sources,
                measured_geometry=geom,
                outcomes={arm: {key: evaluated[source][0][key] for key in (
                    "success", "steps", "reason", "stable_mug_after_opening", "terminal_detached_first")}
                    for arm, source in sources.items()})


def aggregate(rows):
    complete = [row for row in rows if all(row["outcomes"][arm]["stable_mug_after_opening"] is not None for arm in ARMS)]
    counts = {}
    for arm in ARMS:
        estimates = [r["outcomes"][arm] for r in rows]
        geometry = [r["measured_geometry"][arm] for r in rows
                    if set(r["measured_geometry"]) == set(ARMS)]
        held = [r["opening_excess_cm"] for r in geometry if r["contact_bits_at_opening"] == 3]
        counts[arm] = dict(success=sum(r["success"] for r in estimates),
                           terminal_detached_first=sum(r["terminal_detached_first"] for r in estimates),
                           stable_verified=sum(r["stable_mug_after_opening"] is True for r in estimates),
                           stable_observable=sum(r["stable_mug_after_opening"] is not None for r in estimates),
                           stable_common=sum(r["outcomes"][arm]["stable_mug_after_opening"] is True for r in complete),
                           geometry_matched=len(geometry),
                           mean_opening_excess_cm=float(np.mean([r["opening_excess_cm"] for r in geometry])) if geometry else None,
                           opening_held=len(held), mean_opening_excess_held_cm=float(np.mean(held)) if held else None)
    def flips(metric, selected):
        gained = [r["case"] for r in selected if r["outcomes"]["margin"][metric] and not r["outcomes"]["coordinate"][metric]]
        lost = [r["case"] for r in selected if r["outcomes"]["coordinate"][metric] and not r["outcomes"]["margin"][metric]]
        return dict(margin_gains=gained, margin_losses=lost)
    return dict(n=len(rows), matched_stable_denominator=len(complete), counts=counts,
                positive_budget=sum(bool(r["event"] and r["event"]["offset"]) for r in rows),
                action_differences=sum(r["first_action_difference"] is not None for r in rows),
                actual_trajectories=sum(r["physical_rollouts"] for r in rows),
                stable_flips=flips("stable_mug_after_opening", complete), success_flips=flips("success", rows))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("pilot", "full"))
    cli.add_argument("out", type=Path)
    cli.add_argument("folders", type=Path, nargs="+")
    args = cli.parse_args()
    locked, cohort = read(PLAN), read(COHORT)
    assert filehash(COHORT) == locked["cohort_sha256"] and cohort["protected_cases_read"] == 0
    assert all(filehash(path) == h for path, h in locked["sources"].items())
    ref = {r["task"]: r["reference"] for r in read(SUPPORT)["references"] if tuple(r["role"]) == FIRST and r["reference"]}
    rows = [validate_case(folder, locked, cohort, ref) for folder in args.folders]
    want = locked["pilot"] if args.mode == "pilot" else locked["pilot"] + locked["panel"]
    assert len(rows) == len(want) == len({r["case"] for r in rows}) and {r["case"] for r in rows} == set(want)
    groups = dict(all=rows, clean=[r for r in rows if r["category"] == "Clean"],
                  ood=[r for r in rows if r["category"] != "Clean"])
    groups.update((k, [r for r in rows if r["category"] == k]) for k in sorted({r["category"] for r in rows} - {"Clean"}))
    summary = {k: aggregate(v) for k, v in groups.items()}
    write(args.out, dict(scope=args.mode, case_lock=filehash(PLAN), protected_cases_read=0,
                        physical_starts=len({r["physical_start"] for r in rows}), summary=summary, rows=rows))
    print(summary, flush=True)
