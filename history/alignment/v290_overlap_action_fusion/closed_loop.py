"""Score midpoint fusion with the same locked native checkpoint and direct cases."""

from argparse import ArgumentParser
from pathlib import Path
import tarfile
from unittest.mock import patch

import numpy as np

from v33.common import ROOT, SHARED, digest, now, sha, write
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v282_placement_policy.finalize import stage_checkpoint
from v288_residual_release_policy import capacity as ledger
from v289_observation_refresh import closed_loop as original

from . import calibrate
from .mixer import MidpointMixer, self_test


BASE = calibrate.BASE
OUT = BASE / "closed_loop"
PLAN = BASE / "closed_loop_plan.json"
ARM = "native_overlap_midpoint"
SCORE_TRIAL = original.trial
ORIGINAL_CHECKED = original.checked


def freeze():
    assert not PLAN.exists()
    self_test()
    capture,audit = (BASE/"submission.txt").read_text().splitlines()
    for job in (capture,audit):
        slurm_done(job)
    cal = calibrate.checked()
    result = read(BASE/"verified.json")
    equal = read(BASE/"fixed_controls.json")
    assert result["plan"] == equal["plan"] == cal["identity_sha256"]
    assert result["training_examples"] == 616 and result["validated_examples"] == 142
    assert result["original_clean_only"] and result["new_scored_rollouts"] == 0
    if result["paired_calibrated_minus_controls_95"]["equal_average"][1] < 0:
        weights = result["coefficient"]
        assert all(result["paired_calibrated_minus_controls_95"][k][1] < 0 for k in ("old_tail","fresh"))
        selected = "clean_calibrated"
    else:
        assert all(q[1]<0 for q in equal["pair_ci"].values())
        weights,selected = [.5]*4,"equal_average"
    p,protocol = ORIGINAL_CHECKED()
    assert p["checkpoint"] == cal["checkpoint"] and p["cases"] == [r["case_id"] for r in protocol["cases"]]
    files = [Path(__file__),BASE/"mixer.py",BASE/"CLOSED_GPU.sbatch",BASE/"CLOSED_AUDIT_CPU.sbatch",
             BASE/"PUBLISH_CPU.sbatch",BASE/"plan.json",BASE/"verified.json",BASE/"fixed_controls.json",original.PLAN,
             ROOT/"alignment/v289_observation_refresh/closed_loop.py"]
    plan = dict(p,utc=now(),recipesource=p["identity_sha256"],arm=ARM,coefficient=weights,selected=selected,
                selection="Calibrated only if it outperforms the fixed equal blend on held clean; otherwise use the simpler equal blend if it beats both single plans.",
                fusion_rule="Only same-seed midpoints; discard stale angles when gripper plans differ; clear plan tail per trial.",
                sources={str(f):sha(f) for f in files})
    del plan["identity_sha256"]
    plan["identity_sha256"] = digest(plan)
    write(PLAN,plan)
    print("FROZEN_CLEAN_MIDPOINT_RULE",plan["identity_sha256"],selected,weights,flush=True)


def checked():
    inherited,protocol = ORIGINAL_CHECKED()
    p = read(PLAN)
    assert p["identity_sha256"] == digest({k:v for k,v in p.items() if k!="identity_sha256"})
    assert p["recipesource"] == inherited["identity_sha256"] and p["first_block_hash"] == inherited["first_block_hash"]
    assert p["clean_only_policy"] and p["no_plus_fit"]
    assert all(sha(f)==h for f,h in p["sources"].items())
    return p,protocol


def trial(policy, worker, pipe, case, path, plan):
    state = MidpointMixer(plan["coefficient"])
    raw_blocks, used = [], []
    ordinary = policy.runtime.predict_action

    def predict(observation,seed):
        raw = ordinary(observation,seed)
        value, mixed = state.apply(raw,original.policy_seed(seed-7))
        raw_blocks.append(raw.copy())
        used.append(mixed)
        return value

    with patch.object(policy.runtime,"predict_action",predict):
        result = SCORE_TRIAL(policy,worker,pipe,case,path,plan)
    np.save(path/"raw_unmixed_chunks.npy",np.asarray(raw_blocks),allow_pickle=False)
    write(path/"mixing.json",dict(seed_time_base="original eight-step boundaries",used=used,
                                 coefficient=plan["coefficient"],raw_sha256=sha(path/"raw_unmixed_chunks.npy")))
    return result


def archive(directory, results):
    p,_ = checked()
    bundle = OUT/"native_overlap_midpoint_evidence.tar.gz"
    with tarfile.open(bundle,"x:gz",compresslevel=6) as out:
        out.add(directory,arcname=directory.name)
        out.add(PLAN,arcname=PLAN.name)
        for i,row in enumerate(results):
            d = OUT/f"shard{i//20}"/row["case_id"]
            raw = np.load(d/"raw_unmixed_chunks.npy",allow_pickle=False)
            plan = np.load(d/"planned_chunks.npy",allow_pickle=False)
            receipt = read(d/"mixing.json")
            assert receipt["raw_sha256"]==sha(d/"raw_unmixed_chunks.npy") and receipt["coefficient"]==p["coefficient"]
            state = MidpointMixer(p["coefficient"])
            for j,(before,after,used) in enumerate(zip(raw,plan,receipt["used"],strict=True)):
                expected, mixed = state.apply(before,original.policy_seed(j))
                np.testing.assert_array_equal(after,expected)
                assert used is mixed
            files = ("actions.npy","planned_chunks.npy","raw_unmixed_chunks.npy","action_trace.json","mixing.json","reset.json",
                     "metadata.json","canonical_start_guard.json","raw_initial_state_guard.json","policy_timing.json","initial_sim_state.npy")
            for f in [*(d/k for k in files), *d.glob("simulator_rollout.mp4")]:
                out.add(f,arcname=str(f.relative_to(OUT)))
    write(OUT/"archive_receipt.json",dict(utc=now(),asset=str(bundle),sha256=sha(bundle),bytes=bundle.stat().st_size,
          actual_executed_rows=len(results),plan=p["identity_sha256"],scores_sha256=sha(directory)))


def publish(audit_job):
    slurm_done(audit_job)
    proof = read(OUT/"archive_receipt.json")
    p,_ = checked()
    source = Path(proof["asset"])
    assert proof["plan"]==p["identity_sha256"] and proof["actual_executed_rows"]==140
    assert proof["sha256"]==sha(source) and proof["scores_sha256"]==sha(OUT/"verified.json")
    target = SHARED/"assets/cosmos_visual_alignment"/BASE.name/source.name
    with storage_snapshot_lock():
        room = ledger.capacity()
        forecast = room["projected_bytes"]+(0 if target.exists() else proof["bytes"]+4096)
        ok = room["admitted"] and forecast<=room["limit"]
        if ok:
            stage_checkpoint(source,target)
            assert sha(target)==proof["sha256"]
    write(OUT/"final_publication.json",dict(utc=now(),published=ok,actual_team_limit=room["limit"],
                        projected_bytes=forecast,asset=str(target if ok else source),sha256=proof["sha256"]))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","score","audit","publish"))
    cli.add_argument("args",nargs="*")
    cfg = cli.parse_args()
    if cfg.stage == "freeze":
        freeze()
    elif cfg.stage == "publish":
        publish(*cfg.args)
    else:
        with patch.multiple(original,OUT=OUT,ARM=ARM,checked=checked,trial=trial,archive=archive):
            if cfg.stage == "score":
                original.score(int(cfg.args[0]))
            else:
                original.audit(*cfg.args)
