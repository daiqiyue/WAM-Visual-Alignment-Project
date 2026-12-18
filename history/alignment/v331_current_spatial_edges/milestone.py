"""Independently read and pair stage checkpoints while the training job runs."""

import argparse
import json
from pathlib import Path
from time import sleep

import numpy as np

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v227_clean_metric_geometry.depth import read

from . import audit, train


def read_complete_lines(path):
    return [json.loads(line) for line in path.read_text().split("\n")[:-1] if line]


def action_delta(a,b):
    return {k:v for k,v in audit.compare(a,b).items() if k!="spatial"}


def inspect(job,step,p,run):
    trace=run/"updates.jsonl"
    initial_path=run/"initial.json"
    prefix=step-10000
    val=run/f"validation_{step}.json"
    receipt_path=run/f"checkpoint_{step}_receipt.json"
    if not all(f.is_file() for f in (trace,initial_path,val,receipt_path)):
        return False
    receipt=read(receipt_path)
    checkpoint=Path(receipt["path"])
    assert checkpoint.name==f"checkpoint_{step}.pt.gz" and checkpoint.parent==run
    assert checkpoint.stat().st_size==receipt["bytes"] and sha(checkpoint)==receipt["sha256"]
    updates=read_complete_lines(trace)[:prefix]
    assert len(updates)==prefix and all(row["step"]==spec["index"]+1 and row["key"]==spec["key"]
                                        for row,spec in zip(updates,p["schedule"][:prefix],strict=True))
    assert len([r for r in updates if r["spatial"] is not None])==prefix-3
    initial,actual=read(initial_path),read(val)
    matched_file=train.baseline.NATIVE/f"validation_{step}.json"
    matched=None
    if matched_file.exists():
        control=read(matched_file)["action_windows"]
        assert len(control)==len(actual)
        assert [r["key"] for r in control]==[r["key"] for r in actual]
        keys={r["key"]:r for r in actual}
        reference=[dict(keys[r["key"]],mae=r["mae"],first_four=r["first_four"]) for r in control]
        matched=action_delta(actual,reference)
    layer_start=np.array([r["per_reader_view"] for r in initial])
    layer_end=np.array([r["per_reader_view"] for r in actual])
    assert layer_start.shape==layer_end.shape==(142,8,2)
    assert np.isfinite(layer_start).all() and np.isfinite(layer_end).all()
    evidence={str(f):sha(f) for f in (initial_path,val,receipt_path,*([matched_file] if matched is not None else []))}
    dest=train.BASE/f"verified_stage_{step}.json"
    assert not dest.exists()
    write(dest,dict(utc=now(),job=job,plan=p["identity_sha256"],stage=step,
                    confirmed_updates=prefix,unique_train_episodes=len({r["window"]["episode_index"] for r in p["schedule"][:prefix]}),
                    held_windows=142,held_episodes=71,model_fit_original_clean_only=True,not_a_rollout=True,
                    vs_initial=audit.compare(actual,initial),action_vs_matched=matched,
                    summary_reader_view=dict(initial=layer_start.mean(0).tolist(),stage=layer_end.mean(0).tolist()),
                    checkpoint=receipt["sha256"],evidence=evidence))
    print("SPATIAL_MILESTONE_INDEPENDENT",step,dest,flush=True)
    return True


def watch(job):
    p=train.checked()
    run=train.BASE/f"GPU_{job}_full"
    for step in (10750,12500):
        if (train.BASE/f"verified_stage_{step}.json").exists():
            continue
        while not inspect(job,step,p,run):
            state=observe(job)[0]
            if state not in ("RUNNING","PENDING","CONFIGURING","COMPLETING","not_yet_visible"):
                if inspect(job,step,p,run):
                    break
                raise RuntimeError(f"Job {job} ended in {state} without stage {step}")
            sleep(30)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    watch(parser.parse_args().job)
