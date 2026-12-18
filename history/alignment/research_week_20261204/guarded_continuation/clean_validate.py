"""Test the frozen empty-grasp rule on separate clean demonstrations."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from ..camera_geometry_gate.qualify import ALIGN, read, sha, write
from ..layout_support_diagnostic.closure_timing import closing_span
from ..residual_goal_readout import extract, recover
from .calibrate import HERE, assess, DETECTOR


CAL = HERE/"clean_calibration/calibration.json"
LABELS = ALIGN/"v318_original_grasp_events"


def run(task, out):
    model = read(CAL)
    assert model["plus_training_inputs"]==0
    assert all(sha(Path(p))==h for p,h in model["sources"].items())
    plan=extract.locked()
    original=plan["tasks"][str(task)]
    proof=read(LABELS/"verified.json")
    assert proof["original_clean_only"] and proof["no_policy_updates"]
    annotation,=LABELS.glob(f"CPU_*_t{task}/completed.json")
    assert sha(annotation)==proof["sources"][str(annotation)]
    by_episode={r["episode"]:r for r in read(annotation)["rows"]}
    calibration=read(DETECTOR)
    recover.WIDTH=512*1024
    result=[]
    counts=Counter()
    cohort=[r for r in original["records"] if r["split"]=="validation"]
    with recover.RecoverableRange(original["url"],byte_limit=512*1024**2) as stream,h5py.File(stream,"r") as database:
        for record in cohort:
            e=record["episode"]
            source=by_episode[e]
            assert source["split"]=="validation" and source["raw_demo"]==record["raw_demo"]
            confirmed=sorted({(label["contact_step"],label["target"]) for label in source["labels"]})
            role_candidates=[(step,role) for step,role in confirmed if f"{task}/{role}" in model["floors_m"]]
            counts["confirmed_events"]+=len(confirmed)
            counts["expected_context"]+=len(role_candidates)
            if not role_candidates:
                result.append(dict(task=task,episode=e,events=[],skipped="no_supported_acquisition"))
                continue
            g=database["data"][record["raw_demo"]]
            raw=g["actions"][:]
            source_path=ALIGN.parent/record["source_input"]
            assert sha(source_path)==record["source_input_sha256"]
            with np.load(source_path,allow_pickle=False) as old:
                np.testing.assert_array_equal(raw[old["raw_frames"]],old["expert_actions"])
            pose=np.c_[g["obs/ee_states"][:],g["obs/gripper_states"][:]]
            assert len(pose)==len(raw)
            local=[]
            for step,role in role_candidates:
                span=closing_span(raw[1:,6],step)
                if span is None:
                    continue
                begin,end=span
                start=max(begin-32,0)
                stop=end+1
                measured=assess(dict(pose=pose[start:stop],cmd=raw[1:][start:stop]),calibration)
                if measured is None:
                    continue
                floor=model["floors_m"][f"{task}/{role}"]
                local.append(dict(role=role, contact_step=step, decision_at=start+measured["check"],
                                  width_floor_m=floor, **measured,
                                  would_abort=measured["aperture_m"]<floor and not measured["acquired_at_check"]))
            result.append(dict(task=task,episode=e,events=local))
    assert len(result)==len(cohort)
    out.mkdir()
    write(out/"verified.json",dict(calibration=sha(CAL),original_labels=sha(annotation),task=task,rows=result,
          counts=dict(counts),plus_training_inputs=0,rollouts=0))
    print(task,len(cohort),sum(len(x["events"]) for x in result),flush=True)


def summarize():
    inputs={}
    evaluated=[]
    for t in range(10):
        path,=HERE.glob(f"clean_{t}_CPU_*/verified.json")
        payload=read(path)
        assert payload["task"]==t and payload["calibration"]==sha(CAL)
        assert payload["plus_training_inputs"]==0 and payload["rollouts"]==0
        evaluated.extend(payload["rows"])
        inputs[str(path)]=sha(path)
    assert len(evaluated)==70 and len({r["episode"] for r in evaluated})==70
    with_events=[r for r in evaluated if r["events"]]
    alerts=[r for r in with_events if any(e["would_abort"] for e in r["events"])]
    output=dict(sources=inputs,calibration=sha(CAL),heldout_episodes=len(evaluated),
                evaluated_episodes=len(with_events),events=sum(len(r["events"]) for r in with_events),
                would_interrupt_clean_acquisition=len(alerts),alerts=alerts,plus_training_inputs=0,rollouts=0)
    write(HERE/"clean_verified.json",output)
    print({k:v for k,v in output.items() if k not in ("sources","alerts")},flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("task","summarize"))
    p.add_argument("--task",type=int)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.mode=="task":
        run(a.task,a.out)
    else:
        summarize()
