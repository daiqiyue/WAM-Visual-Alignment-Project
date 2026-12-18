"""Run the matched native continuation with the clean visual residual target."""

from argparse import ArgumentParser
from collections import defaultdict
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, digest, now, sha, write
from v107_action_key_main.common import assert_training_allowed
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v154_wrist_metric_correspondence.storage import EVAL_BYTES, TRAIN_BYTES
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v229_wrist_depth_policy import prepare as matched
from v237_grip_relative_surface.admit import command
from v276_expert_release_waypoint import readout
from v282_placement_policy import production as placement
from v285_release_policy import production as release
from v287_release_visual_residual import probe, qualifier

from . import capacity as storage


BASE, OUT, ASSETS = storage.BASE, storage.OUT, storage.ASSETS
PLAN = OUT / "plan.json"
ARM = "clean_visual_release_residual"


def checked():
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert p["original_clean_only"] and p["no_plus_fit"] and all(sha(f)==h for f,h in p["sources"].items())
    return p


def freeze():
    assert_training_allowed()
    assert not PLAN.exists()
    main, previous = matched.checked(), release.checked()
    fit = read(qualifier.PLAN)
    assert fit["identity_sha256"] == digest({k:v for k,v in fit.items() if k!="identity_sha256"})
    assert fit["original_clean_only"] and all(sha(f)==h for f,h in fit["sources"].items())
    jobs = probe.BASE / "gradient_recovery_submission.txt"
    gpu, cpu = jobs.read_text().splitlines()
    for job in (gpu,cpu):
        slurm_done(job)
    accepted, proof = qualifier.OUT / "verified.json", qualifier.OUT / f"GPU_{gpu}/completed.json"
    test, gradient = read(accepted), read(proof)
    assert test["status"] == "completed" and test["no_new_policy_updates"] and test["source"] == sha(proof)
    assert test["plan"] == fit["identity_sha256"] == gradient["plan"] and test["examples"] == 18
    assert fit["source_checkpoint"] == main["checkpoint"] == previous["checkpoint"]
    assert gradient["exact_restored_and_unchanged"] and gradient["update_count"] == gradient["new_rollouts"] == 0

    regular, terminal = map(Path, read(probe.PLAN)["archives"])
    split_path = ROOT / "dataset_split_v3.json"
    split = {r["episode_index"]:(r["split"],r["task_index"]) for r in read(split_path)["episodes"]}
    data = defaultdict(list)
    keys = set()
    for cohort, archive in (("standard",regular),("terminal",terminal)):
        table = read(archive)
        assert table["checkpoint"] == main["checkpoint"]["receipt"]["sha256"]
        for row in table["rows"]:
            w = row["window"]
            key = w["episode_index"],w["frame"]
            assert key not in keys and split[key[0]] == (w["split"], w["task_index"])
            keys.add(key)
            data[w["split"]].append(dict(window=w,design=readout.parts(row)["proprio"].tolist(),
                                         target=row["target_m"],cohort=cohort))
    train,held = (data[x] for x in ("train","validation"))
    episodes = {r["window"]["episode_index"] for r in train}
    assert [len(train),len(held),len(episodes)] == [725,156,258] and fit["train_count"] == len(train)
    assert not episodes & {r["window"]["episode_index"] for r in held}
    window_key = lambda row: (row["window"]["episode_index"], row["window"]["frame"])
    index = {window_key(row):i for i,row in enumerate(train)}
    order = [index[window_key(row)] for row in matched.label_order(train)]
    assert len(set(order)) == len(train)
    schedule = [dict(spec,wrist=order[(i//4)%len(order)] if i%4==3 else None)
                for i,spec in enumerate(main["schedule"])]
    assert len(schedule) == 5000 and len({r["window"]["episode_index"] for r in schedule}) == 308
    assert set(range(len(train))) == {r["wrist"] for r in schedule if r["wrist"] is not None}
    assert all({k:r[k] for k in ("index","key","window")} == {k:s[k] for k in ("index","key","window")}
               for r,s in zip(schedule,previous["schedule"],strict=True))
    if not storage.LEDGER.exists():
        storage.freeze()
    files = (Path(__file__),Path(storage.__file__),Path(placement.__file__),Path(release.__file__),release.PLAN,
             matched.PLAN,qualifier.PLAN,probe.PLAN,probe.BASE / "verified.json",accepted,
             proof,regular,terminal,split_path,storage.LEDGER,jobs,
             *(BASE/f for f in ("TRAIN_GPU.sbatch","VERIFY_CPU.sbatch","DEVELOPMENT_CPU.sbatch","DEVELOPMENT_GPU.sbatch")))
    p = {k:main[k] for k in ("checkpoint","anchor_plan","control","validation_indices","cases","protocol")}
    p.update(utc=now(),arm=ARM,original_clean_only=True,no_plus_fit=True,training_labels=train,held_labels=held,
             design="five-fold clean-only visual release residual after discounting proprioception and demonstration time",
             new_updates=5000,endpoint=15000,schedule=schedule,auxiliary_weight=test["fixed_auxiliary_weight"],
             gradient_qualification=gradient["rows"],maximum_shared_reservation=TRAIN_BYTES+EVAL_BYTES,
             vision_weight=np.concatenate([np.asarray(x).ravel() for x in fit["frozen_readout"]]).tolist(),
             sources={str(f):sha(f) for f in files})
    with storage_snapshot_lock():
        state = storage.capacity()
        forecast = state["projected_bytes"] + TRAIN_BYTES + EVAL_BYTES
        write(OUT/"capacity_at_admission.json",dict(utc=now(),baseline=state,projected_bytes=forecast))
        assert state["admitted"] and forecast <= state["limit"], forecast
        p["identity_sha256"] = digest(p)
        write(PLAN,p)
    print("CLEAN_RESIDUAL_RELEASE_LOCKED",p["identity_sha256"],forecast,flush=True)


def admit():
    OUT.mkdir(exist_ok=True)
    with (OUT/"launch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert not (OUT/"submission.json").exists()
        if not PLAN.exists():
            freeze()
        p = checked()
        placement.preflight(p)
        prior = storage.release_finalizer()
        launched = []

        def hold(script,*args):
            job = command("sbatch","--hold","--parsable","--kill-on-invalid-dep=yes",*args,str(BASE/script)).split(";")[0]
            assert job.isdecimal()
            launched.append(job)
            return job

        try:
            train = hold("TRAIN_GPU.sbatch")
            audit = hold("VERIFY_CPU.sbatch",f"--dependency=afterok:{train}")
            direct = hold("DEVELOPMENT_CPU.sbatch",f"--dependency=afterok:{train}:{audit}:{prior}")
            archive = hold("FINALIZE_CPU.sbatch",f"--dependency=afterok:{direct}")
            write(OUT/"submission.json",dict(utc=now(),identity_sha256=p["identity_sha256"],training_job=train,
                  verification_job=audit,direct_job=direct,finalize_job=archive,previous_shared_writer=prior,new_updates=5000))
        except BaseException:
            if launched:
                command("scancel",*launched)
            raise
        command("scontrol","release",*reversed(launched))
        print("CLEAN_RESIDUAL_RELEASE_SUBMITTED",train,audit,direct,archive,flush=True)


def train():
    with patch.multiple(placement,OUT=OUT,checked=checked,reference_calibration=release.calibration):
        placement.train()


def development(shard):
    with patch.multiple(placement,BASE=BASE,OUT=OUT,PLAN=PLAN,ARM=ARM,ASSETS=ASSETS,
                        checked=checked,capacity=storage.capacity):
        placement.development(shard)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("admit","train","development"))
    cli.add_argument("--shard",type=int,choices=range(7))
    args = cli.parse_args()
    if args.stage == "development":
        development(args.shard)
    else:
        {"admit":admit,"train":train}[args.stage]()
