"""Publish the audited compact rollouts once upstream writers have finished."""

from argparse import ArgumentParser

from v33.common import SHARED, now, sha, write
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v282_placement_policy.finalize import stage_checkpoint
from v288_residual_release_policy import capacity as ledger, production as residual

from . import closed_loop as evaluation


def publish(audit_job):
    slurm_done(audit_job)
    slurm_done(read(residual.OUT/"submission.json")["finalize_job"])
    out = evaluation.OUT
    plan,_ = evaluation.checked()
    results = read(out/"verified.json")
    archive = read(out/"archive_receipt.json")
    assert results["plan"] == plan["identity_sha256"] and results["new_score_count"] == 140
    source = out/"native_refresh4_evidence.tar.gz"
    assert source.stat().st_size == archive["bytes"] and sha(source) == archive["sha256"]
    target = SHARED/"assets/cosmos_visual_alignment"/evaluation.BASE.name/source.name
    with storage_snapshot_lock():
        room = ledger.capacity()
        forecast = room["projected_bytes"] + (0 if target.exists() else archive["bytes"]+4096)
        eligible = room["admitted"] and forecast <= room["limit"]
        if eligible:
            stage_checkpoint(source,target)
            assert sha(target) == archive["sha256"]
    write(out/"final_publication.json",dict(utc=now(),published=eligible,projected_bytes=forecast,capacity_limit=room["limit"],
          asset=str(target if eligible else source),sha256=archive["sha256"],scores_sha256=sha(out/"verified.json")))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("audit_job")
    publish(parser.parse_args().audit_job)
