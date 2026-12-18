"""Audit support for receiver-relative labels without training a new head."""
from argparse import ArgumentParser
from collections import defaultdict
from math import dist
from pathlib import Path
from statistics import mean, median
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"xyz_oracle"))
from run import TARGET, filehash


def run():
    sources = json.loads((HERE.parent/"transfer_lock.json").read_bytes())["sources"]
    original, = [(Path(p),ch) for p,ch in sources.items() if p.endswith("/input_lock.json")]
    source,checksum = original
    assert filehash(source) == checksum
    data = json.loads(source.read_bytes())
    assert data["plus_training_inputs"] == 0
    treatments = json.loads((HERE/"lock.json").read_bytes())["targets"]
    training_reference = HERE.parents[1]/"release_orientation/release_timing_reference.json"
    bands = json.loads(training_reference.read_bytes())
    assert bands["scope"] == "original clean training frames only" and bands["plus_training_inputs"] == 0
    values = []
    for split in ("train","validation"):
        for key,row in data["cases"][split].items():
            task = row["task"]
            if row["goal"] != TARGET or task not in (0,1):
                continue
            reference = treatments[str((4,6)[task])]
            base_xy = reference["plate"][:2]
            support_radius = bands["tasks"][str(task)]["release_xy_p90_m"]
            offset = reference["mug_offset"][:2]
            x = [a-b for a,b in zip(row["xyz"][:2],offset)]
            live_xy = row["receiver"][:2]
            actual = dist(live_xy,x)
            nominal = dist(base_xy,x)
            values.append(dict(split=split,task=task,episode=row["episode"],key=key,lead=row["lead"],
                               live_required_cm=100*actual,nominal_required_cm=100*nominal,
                               receiver_prior_error_cm=100*dist(base_xy,live_xy),
                               radius_cm=100*support_radius,
                               true_outside=actual>support_radius,prior_outside=nominal>support_radius))
    assert not {r["episode"] for r in values if r["split"]=="train"} & {
        r["episode"] for r in values if r["split"]=="validation"}
    assert {(r["split"],r["lead"]) for r in values} == {
        (split,lead) for split in ("train","validation") for lead in (0,8,16)}
    groups = defaultdict(list)
    for row in values:
        groups[(row["split"],row["lead"])].append(row)
    summary = []
    for (split,lead),rows in sorted(groups.items()):
        independent = {r["episode"] for r in rows}
        assert len(independent)==len(rows)
        summary.append(dict(split=split,lead=lead,episodes=len(independent),
                            mean_prior_error_cm=mean(r["receiver_prior_error_cm"] for r in rows),
                            median_required_cm=median(r["live_required_cm"] for r in rows),
                            outside_demonstrated_band=sum(r["true_outside"] for r in rows),
                            prior_changes_band_class=sum(r["true_outside"]!=r["prior_outside"] for r in rows),
                            truth_xy_needed_over_3cm=sum(r["live_required_cm"]>3 for r in rows)))
    return dict(source=str(source),source_sha256=checksum,reference=str(training_reference),
                reference_sha256=filehash(training_reference),input_lock_sha256=filehash(HERE/"lock.json"),
                new_model_fits=0,plus_inputs=0,summary=summary,rows=values)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE/"clean_support.json")
    args = parser.parse_args()
    result = run()
    with args.out.open("x") as out:
        json.dump(result,out,indent=2,allow_nan=False)
    print(json.dumps(result["summary"],indent=2))
