"""Read eight-step closure events in exact replays of the existing v184 policy."""

from pathlib import Path
from statistics import median

from v33.common import ROOT, sha, write
from v166_clean_object_motion_readout.probe import read


BASE = Path(__file__).resolve().parent
ALIGNMENT = ROOT / "alignment"
ARCHIVE = ALIGNMENT / "v208_query_free_background_mechanics"
REPORT = ALIGNMENT / "reports/shared_failure_grasp_stages_6arms_20261121.json"


def events(samples, delay, history):
    assert samples[0][0] is None and all(isinstance(s[0], bool) for s in samples[1:])
    close = [row[0] for row in samples[1:]]
    contact = [any(row[1]) for row in samples]
    for start, commanded_close in enumerate(close):
        if not commanded_close or (start and close[start - 1]):
            continue
        end = start + delay
        if end >= len(samples) or not all(close[start:end]):
            continue
        if not any(contact[end - history + 1:end + 1]):
            yield dict(closed_state_step=end, any_earlier_goal_contact=any(contact[:end - history + 1]),
                       later_goal_contact=any(contact[end + 1:]))


def summarize(rows):
    hits = [row for row in rows if row]
    return dict(cases=len(rows), has_marker=len(hits), events=sum(map(len, hits)),
                marker_before_any_goal_contact=sum(any(not e["any_earlier_goal_contact"] for e in row) for row in hits),
                later_goal_contact_after_first_marker=sum(row[0]["later_goal_contact"] for row in hits),
                first_marker_median_step=median(row[0]["closed_state_step"] for row in hits) if hits else None)


def main():
    plan_path = BASE / "plan.json"
    plan = read(plan_path)
    delay, history = plan["command_delay"], plan["proprio_history"]
    report = read(REPORT)
    background = {r["case"]: r for r in report["rows"]}
    sources = {str(path): sha(path) for path in (Path(__file__), REPORT, plan_path)}
    cases = {}
    for part in range(2):
        verification = ARCHIVE / f"part{part}/verified.json"
        assert report["source_sha256"][str(verification)] == sha(verification)
        summary = read(verification)
        folder = verification.parent / f"GPU_{summary['job']}"
        completion = folder / "completed.json"
        assert summary["receipt_sha256"] == sha(completion)
        checks = read(completion)
        sources[str(verification)] = sha(verification)
        for case, outcome in summary["results"]["query_free"]["results"].items():
            assert case not in cases
            location = folder / "query_free" / case
            assert checks["hashes"][f"query_free/{case}"] == sha(location / "completed.json")
            result = read(location / "completed.json")
            assert result["exact_start"] and result["exact_termination"]
            source = location / "contact_trace.json"
            checksum = sha(source)
            assert result["hash_sources"][source.name] == checksum
            samples = read(source)["samples"]
            assert len(samples) - 1 == outcome["steps"] and all(samples[-1][-1]) == outcome["success"]
            cases[case] = dict(success=outcome["success"], events=list(events(samples, delay, history)),
                               contact_sha256=checksum)
    assert len(cases) == 60 and len(background) == 40 and set(background) <= set(cases)
    assert all(cases[key]["success"] for key in cases.keys() - background.keys())
    groups = {
        "clean": sorted(cases.keys() - background.keys()),
        "background_v184_pass": [key for key in background if cases[key]["success"]],
        "background_v184_fail": [key for key in background if not cases[key]["success"]],
        "background_common_six_fail": [key for key, item in background.items() if item["all_six_failed"]],
    }
    counts = {group: summarize([cases[key]["events"] for key in members]) for group, members in groups.items()}
    output = BASE / "archived_goal_contact_opportunity.json"
    assert not output.exists()
    write(output, dict(status="completed", scope="archived goal-subject contact only; no measured aperture or policy",
                       closure_delay=delay, contact_history=history, counts=counts, cases=cases, sources=sources,
                       new_scored_rollouts=0, policy_updates=0))
    for group, value in counts.items():
        print(group, value, flush=True)


if __name__ == "__main__":
    main()
