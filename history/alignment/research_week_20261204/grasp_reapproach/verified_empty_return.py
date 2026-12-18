"""Measure action opportunity at development alarms with verified physical emptiness."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from ..camera_geometry_gate.qualify import read, sha, write
from ..first_grasp_gate import direct as first, shadow as panel
from ..later_grasp_gate import direct as later
from ..layout_support_diagnostic.closure_timing import read_bank
from . import carry_check, carry_return, contact_transfer


HERE = carry_return.HERE
RESULTS = HERE / "verified_empty_return"
LOCK = RESULTS / "lock.json"
TRANSFER = HERE / "contact_transfer_verified.json"
PHYSICS = HERE / "alarm_physics_verified.json"
REPORT = RESULTS / "verified.json"


def freeze():
    transfer = read(TRANSFER)
    assert transfer["lock"] == sha(contact_transfer.LOCK) and transfer["plus_training_inputs"] == 0
    assert transfer["labels"] == {"held": 43, "unheld": 16}
    ground = {r["case"]: r for r in read(PHYSICS)["rows"]}
    development = panel.checked()
    parent = read(carry_check.BASE)
    before = {r["case"]: r for r in parent["rows"]}
    earlier = {r["case"]: r["receipt"] for r in read(later.EARLIER)["rows"]}
    assert parent["lock"] == sha(later.LOCK) and parent["plus_training_inputs"] == 0
    cases = {}
    files = {Path(__file__), HERE / "verified_empty_return.md", HERE / "VERIFIED_EMPTY_RETURN_GPU.sbatch",
             HERE / "VERIFIED_EMPTY_RETURN_REPORT.sbatch", TRANSFER, PHYSICS, contact_transfer.LOCK,
             carry_check.LOCK, carry_check.BASE, later.EARLIER, first.LOCK, later.LOCK,
             Path(carry_return.__file__), Path(carry_check.__file__), Path(first.__file__), Path(later.__file__),
             panel.PLAN, panel.RECEIPTS, later.CALIBRATION, later.shadow.LOCK}
    _, _, bank_sources = read_bank()
    files.update(bank_sources)
    for row in transfer["rows"]:
        if row["class_name"] != "unheld":
            continue
        cid = row["case"]
        witness = ground[cid]["first_carry_alarm"]
        assert not witness["contact"]["recent_bilateral_contact"]
        assert not witness["contact"]["on_goal"]
        assert (row["tick"], row["role"]) == (witness["tick"], witness["contact"]["role"])
        candidate = before[cid]
        replacement = candidate["new_direct_receipt"] or earlier[cid]
        if replacement:
            marker = Path(replacement)
            reference = marker.with_name("verified.json")
            marker_doc = read(marker)
            assert sha(reference) == (marker_doc.get("receipt") or marker_doc["source"])
            files.add(marker)
        else:
            meta = development["records"][cid]
            reference = Path(meta["receipt"])
            assert sha(reference) == meta["digest"]
        assert read(reference)["success"] == ground[cid]["guarded_outcome"] == bool(candidate["later_grasp"])
        proposal = {k: witness[k] for k in ("tick", "aperture_m", "floor_m", "donors")}
        proposal["role"] = row["role"]
        cases[cid] = dict(proposal=proposal, parent=str(reference),
                          parent_success=ground[cid]["guarded_outcome"], category=candidate["category"])
        files.add(reference)
    for p, digest in read(panel.RECEIPTS)["receipts"].items():
        path = Path(p)
        record = read(path)
        cid = record["case"]
        if cid in cases and record["condition"] == "native":
            assert "native" not in cases[cid] and sha(path) == digest
            assert record["first"] == read(Path(cases[cid]["parent"]))["first"]
            cases[cid]["native"] = str(path)
            files.add(path)
    assert len(cases) == 16 and all("native" in row and row["category"] != "Clean" for row in cases.values())
    assert sum(row["parent_success"] for row in cases.values()) == 3
    order = sorted(cases, key=lambda cid: (development["records"][cid]["case"]["expected_noise_code"] >= 41, cid))
    groups = [order[:1], *[[cid] for cid in order[1:]]]
    RESULTS.mkdir()
    write(LOCK, dict(sources={str(p): sha(p) for p in sorted(files)}, cases=cases, groups=groups,
                     checkpoint=development["checkpoint"], selection="all 16 verified empty first alarms",
                     step_limit=520, plus_training_inputs=0, model_updates=0,
                     min_net_gain=3, max_lost_successes=1))
    print("Frozen verified-empty return", len(cases), "previously solved", 3, "smoke", groups[0], flush=True)


def scoped():
    context = ExitStack()
    context.enter_context(patch.object(carry_return, "LOCK", LOCK))
    context.enter_context(patch.object(carry_return, "HERE", RESULTS))
    return context


def report():
    with scoped():
        plan = carry_return.checked()
        records = {cid: carry_return.accepted(cid) for cid in plan["cases"]}
    assert len(records) == 16 and all(records.values())
    counts, pairs = Counter(), []
    for cid, item in plan["cases"].items():
        score = records[cid]
        before, after = bool(item["parent_success"]), bool(score["success"])
        assert score["parent"] == before and score["proposal"] == item["proposal"]
        counts["before"] += before
        counts["after"] += after
        counts["wins"] += after > before
        counts["losses"] += after < before
        pairs.append(dict(case=cid, category=item["category"], before=before, after=after, receipt=score["path"]))
    next_stage = counts["wins"] - counts["losses"] >= plan["min_net_gain"] and counts["losses"] <= plan["max_lost_successes"]
    write(REPORT, dict(lock=sha(LOCK), paired=pairs, metrics=dict(counts), diagnostic_cases=len(pairs),
                       qualifies_action_opportunity=next_stage, deployed_policy_result=False, plus_training_inputs=0))
    print("Verified empty-alarm diagnostic", dict(counts), "action opportunity", next_stage, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "run", "report"))
    parser.add_argument("slot", nargs="?", type=int)
    args = parser.parse_args()
    if args.mode == "run":
        with scoped():
            carry_return.run(args.slot)
    else:
        {"freeze": freeze, "report": report}[args.mode]()
