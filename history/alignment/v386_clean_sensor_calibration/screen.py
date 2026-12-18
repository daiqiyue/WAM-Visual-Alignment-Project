"""Fit a blind sensor-noise gate only on clean LIBERO-10 and verify frozen actions."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import cv2
import numpy as np

from v33.common import ROOT, digest, now, sha, write
from . import filter


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
REFERENCE = ROOT/"alignment/v384_patch_detail_alignment/plan.json"
MANIFEST = ROOT/"dataset_split_v3.json"


def read(path):
    import json
    return json.loads(Path(path).read_text())


def freeze():
    assert not PLAN.exists()
    cv2.setNumThreads(1)
    filter.fixture()
    source = read(REFERENCE)
    files = (Path(__file__),Path(filter.__file__),REFERENCE,MANIFEST,Path(source["action_reference"]),
             BASE/"FIT_CPU.sbatch",BASE/"SCREEN_GPU.sbatch",BASE/"AUDIT_CPU.sbatch")
    plan = dict(utc=now(),checkpoint=source["checkpoint"],groups=source["groups"],validation=source["validation"],
                action_reference=source["action_reference"],clean_margin=source["clean_limit"],
                only_camera="external",fit_source="original clean only, no augmentation",
                gate="per-task maximum of original calibration-window noise statistics plus fixed margins",
                correction="blind local variance shrinkage and isolated channel repair",
                optimizer_updates=0,plus_inputs=0,sources={str(f):sha(f) for f in files})
    plan["identity_sha256"] = digest(plan)
    write(PLAN,plan)
    print("LOCKED_ORIGINAL_SENSOR_CALIBRATION",plan["identity_sha256"],flush=True)


def checked():
    plan = read(PLAN)
    assert plan["identity_sha256"]==digest({k:v for k,v in plan.items() if k!="identity_sha256"})
    assert all(sha(f)==h for f,h in plan["sources"].items())
    assert plan["plus_inputs"]==plan["optimizer_updates"]==0
    return plan


def fit():
    from v6.data import Windows

    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and "SLURM_JOB_ID" in os.environ
    cv2.setNumThreads(1)
    plan = checked()
    source = Windows("train")
    eligible = {row["episode_index"]:row for row in source.episodes}
    seen,bounds = {},{}
    for task,group in plan["groups"].items():
        scores = defaultdict(list)
        for row in group["episodes"]:
            episode = row["episode"]
            origin = eligible[episode]
            assert origin["split"]=="train" and origin["task_index"]==int(task) and origin["instruction"]==group["instruction"]
            table,frames = source.episode(episode)
            assert len(table)==len(frames["image"])==origin["length"]
            assert episode not in seen and len(set(row["frames"]))==4
            values = [filter.measure(frames["image"][frame])[0] for frame in row["frames"]]
            scores[row["role"]].extend(x.tolist() for x in values)
            seen[episode] = dict(role=row["role"],task=int(task),frames=row["frames"],scores=[v.tolist() for v in values])
        typical = np.median(scores["fit"],axis=0)
        maximum = np.max(scores["calibrate"],axis=0)
        bounds[group["instruction"]] = dict(typical=typical.tolist(),maximum=maximum.tolist())
        print("ORIGINAL_SENSOR_CALIBRATION",task,len(scores["fit"]),len(scores["calibrate"]),flush=True)
    assert set(seen)==set(eligible) and len(seen)==308
    assert sum(r["role"]=="fit" for r in seen.values())==234
    out = BASE/f"CPU_{os.environ['SLURM_JOB_ID']}"; out.mkdir()
    artifact = out/"bounds.json"
    write(artifact,dict(plan=plan["identity_sha256"],bounds=bounds))
    write(BASE/"fit_receipt.json",dict(utc=now(),job=os.environ["SLURM_JOB_ID"],plan=plan["identity_sha256"],
                                        artifact=str(artifact),sha256=sha(artifact),episodes=seen,windows=1232,
                                        optimizer_updates=0,plus_inputs=0,validation_inputs=0))


def artifact():
    proof = read(BASE/"fit_receipt.json")
    assert proof["plan"]==checked()["identity_sha256"]
    assert proof["optimizer_updates"]==proof["plus_inputs"]==proof["validation_inputs"]==0
    path = Path(proof["artifact"])
    assert sha(path)==proof["sha256"]
    return path


def train_atlas():
    record = read(artifact())
    return {k:(np.asarray(v["typical"]),np.asarray(v["maximum"])) for k,v in record["bounds"].items()}


def modify(current,bounds):
    from wrappers.models import CurrentObservation

    stats = bounds.get(current.instruction)
    if stats is None:
        return current,dict(pixels=0,active=[False,False],score=None)
    image,trace = filter.correct(current.image,*stats)
    if image is current.image:
        return current,trace
    return CurrentObservation(image,current.wrist_image,current.proprio,current.instruction),trace


def run():
    import torch
    from v6.data import Windows
    from v218_proprio_memory_projection.screen import losses
    from v259_gallery_attention import probe as gallery
    from v273_wrist_region_action_causality import diagnose as native
    from v316_frozen_fixture_probe_integrity.run import FrozenCheckpointFingerprint
    from v33.common import allocation

    allocation()
    assert "H100" in torch.cuda.get_device_name().upper()
    cv2.setNumThreads(1)
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False
    plan,spec,bank = checked(),gallery.checked(),train_atlas()
    out = BASE/f"GPU_{os.environ['SLURM_JOB_ID']}"; out.mkdir()
    rt = native.restored(out,plan,spec["source_checkpoint"],spec)
    stamp = FrozenCheckpointFingerprint(); before = stamp(rt.model)
    assert before==spec["source_checkpoint"]["fingerprint"]
    rt.model.eval().requires_grad_(False)
    data = Windows("validation"); truth = {r["index"]:r for r in read(plan["action_reference"])["rows"]}
    rows = []
    with torch.no_grad():
        for i in plan["validation"]:
            item = data.get(i)
            assert item["episode_index"]==truth[i]["episode"] and item["split"]=="validation"
            current = item["current"]; seed = 168000+i
            original = native.action(rt,current,seed,native.memory(rt,current,seed))
            candidate,trace = modify(current,bank)
            value = original if candidate is current else native.action(rt,candidate,seed,native.memory(rt,candidate,seed))
            errors = dict(native=losses(rt,original,item),candidate=losses(rt,value,item))
            np.testing.assert_allclose(errors["native"],truth[i]["errors"]["native"],rtol=2e-6,atol=1e-9)
            rows.append(dict(index=i,episode=item["episode_index"],errors=errors,trace=trace,action_changed=not np.array_equal(original,value)))
    assert before==stamp(rt.model) and data.coverage_report()["unique_episodes"]==71
    write(out/"completed.json",dict(utc=now(),plan=plan["identity_sha256"],fit_sha256=sha(artifact()),
                                    rows=rows,frozen=True,optimizer_updates=0,plus_inputs=0))


def audit(job):
    from v166_clean_object_motion_readout.probe import slurm_done

    slurm_done(job)
    plan = checked(); fit = read(BASE/"fit_receipt.json"); slurm_done(fit["job"])
    source = BASE/f"GPU_{job}/completed.json"; raw = read(source); file = artifact()
    assert raw["plan"]==fit["plan"]==plan["identity_sha256"] and raw["frozen"] and raw["fit_sha256"]==sha(file)
    assert raw["optimizer_updates"]==raw["plus_inputs"]==fit["optimizer_updates"]==fit["plus_inputs"]==fit["validation_inputs"]==0
    cohort = defaultdict(list)
    for row in raw["rows"]:
        cohort[row["episode"]].append(row)
    assert [r["index"] for r in raw["rows"]]==plan["validation"] and len(cohort)==71
    assert not set(map(int,fit["episodes"]))&cohort.keys()
    assert len(fit["episodes"])==308 and fit["windows"]==1232
    errors = {k:np.mean([np.mean([r["errors"][k] for r in rows],axis=0) for rows in cohort.values()],axis=0)
              for k in ("native","candidate")}
    ratio = errors["candidate"]/errors["native"]
    write(BASE/"verified.json",dict(utc=now(),job=job,plan=plan["identity_sha256"],source_sha256=sha(source),
                                    finite=True,qualified=bool(max(ratio)<=plan["clean_margin"]),fit=fit["job"],fit_sha256=sha(file),
                                    ratio=ratio.tolist(),errors={k:v.tolist() for k,v in errors.items()},
                                    clean_frames_edited=sum(r["trace"]["pixels"]>0 for r in raw["rows"]),
                                    changed_clean_actions=sum(r["action_changed"] for r in raw["rows"]),
                                    optimizer_updates=0,plus_inputs=0))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("freeze","fit","run","audit")); cli.add_argument("args",nargs="*")
    args = cli.parse_args(); {"freeze":freeze,"fit":fit,"run":run,"audit":audit}[args.mode](*args.args)
