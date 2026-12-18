"""Audit how much earlier the held-mug correction could be tested."""
import json
from pathlib import Path

from run import CUP, HERE, filehash


def run():
    previous = json.loads((HERE / "original_locked.json").read_text())
    source, = [(Path(p), sha) for p,sha in previous["sources"].items()
               if Path(p).name == "carry_retention_verified.json"]
    data_path, expected = source
    assert filehash(data_path) == expected
    registered = json.loads(data_path.read_text())
    retained = {r["case"]: r["retention"]["porcelain_mug_1"]
                for r in registered["records"] if r["case"] in CUP}
    results = json.loads((HERE / "verified.json").read_text())
    assert set(retained) == set(CUP)
    leads = (0,8,16)
    rows = []
    for trial in results["replay_rows"]:
        case = trial["case"]
        data = retained[case]
        opened = data["first_open_after_moving_hold"]
        assert data["stage"] == "bilateral_hold_until_commanded_open"
        first,last = next((a,b) for a,b in data["moving_hold_intervals"] if b==opened)
        assert last==opened
        # Opening is one-based. Immediately before that action the simulator
        # has recorded a state at opened-1, with the prior two states required.
        eligible = {str(lead): opened-1-lead-2>=first for lead in leads}
        assert eligible["0"]
        rows.append(dict(case=case, raw_start=trial["raw_start"],
                         contact_start=first, original_open=opened,
                         eligibility=eligible, xy_only_residual_cm=trial["horizontal_center.release_xy_cm"]))
    return dict(source=str(data_path), sha256=expected, cohorts={
        str(lead): dict(cases=sum(r["eligibility"][str(lead)] for r in rows),
                        raw_starts=len({r["raw_start"] for r in rows if r["eligibility"][str(lead)]}))
        for lead in leads}, rows=rows)


if __name__=="__main__":
    result = run()
    with (HERE/"timing_eligibility.json").open("x") as f:
        json.dump(result, f, indent=2)
    for row in result["rows"]:
        print(row["case"], row["eligibility"], round(row["xy_only_residual_cm"],2))
    print(result["cohorts"])
