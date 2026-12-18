"""Describe the locked per-case results for the research report."""
from argparse import ArgumentParser
import json
from pathlib import Path


def describe(result):
    assert result["cases"] == len(result["case_results"]) == 56 and not result["partial"]
    out = dict(total_switch_disagreements=0, action_changed_at_least_once=0, scopes={})
    for name, group in result["continuation"].items():
        if name in ("ood", "clean"):
            rows = [r for r in result["case_results"] if (r["category"] == "Clean") == (name == "clean")]
        else:
            rows = [r for r in result["case_results"] if r["category"] == name]
        assert len(rows) == group["n"]
        assert all(r["cross_allocation_gate_match"] is not None for r in rows)
        differing = [r for r in rows if r["pose_cut"] != r["visual_cut"]]
        actions = [r for r in rows if r["first_different_action"] is not None]
        assert all(r in differing for r in actions)
        gain = [r for r in rows if r["visual_success"] and not r["pose_success"]]
        loss = [r for r in rows if r["pose_success"] and not r["visual_success"]]
        assert len(gain) == group["paired_gain"] and len(loss) == group["paired_loss"]
        assert all(r in actions for r in [*gain, *loss])
        out["scopes"][name] = dict(different_switch=len(differing), different_actions=len(actions),
                                   positive_cases=gain, negative_cases=loss,
                                   both_switch=sum(r["pose_cut"] is not None and r["visual_cut"] is not None for r in rows),
                                   vision_only=sum(r["pose_cut"] is None and r["visual_cut"] is not None for r in rows),
                                   pose_only=sum(r["visual_cut"] is None and r["pose_cut"] is not None for r in rows),
                                   first_goal_terminal_pose=sum(r["pose_first_complete"] for r in rows),
                                   first_goal_terminal_visual=sum(r["visual_first_complete"] for r in rows))
        if name in ("ood", "clean"):
            out["total_switch_disagreements"] += len(differing)
            out["action_changed_at_least_once"] += len(actions)
    return out


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    data = describe(json.loads(args.report.read_text()))
    with args.summary.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
