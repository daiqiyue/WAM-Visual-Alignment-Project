"""Publish the verified 15k endpoint if the team allocation permits it."""

from argparse import ArgumentParser
import os
from pathlib import Path
from shutil import copyfileobj
from unittest.mock import patch

from v33.common import SHARED, now, sha, write
from v94_parallel_predictive_evaluation.atomic_scan_recovery import scan
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v166_clean_object_motion_readout.probe import slurm_done
from v216_contact_direct import production as accounting
from v227_clean_metric_geometry.depth import read
from v292_capacity_recovery import run as chain
from v307_geometric_file_accounting.recover import regular_file_aware_once
from v310_private_work_capacity import recover

from . import train


def publish(audit_job):
    slurm_done(audit_job)
    verified=train.BASE/"verified.json"
    proof=read(verified)
    assert proof["plan"]==train.checked()["identity_sha256"] and proof["complete_restore"]
    artifact=proof["point"]["receipt"]
    src=Path(artifact["path"])
    assert src.stat().st_size==artifact["bytes"] and sha(src)==artifact["sha256"]
    ledger=read(recover.SUBMISSIONS)
    assert all(sha(path)==h for path,h in ledger["sources"].items())
    private=ledger["private_jobs"]
    assert all(sha(r["script"])==r["sha256"] for r in private.values())
    receipt=train.BASE/"archive_receipt.json"
    assert not receipt.exists()
    dst=SHARED/"assets/cosmos_visual_alignment"/train.BASE.name/"training/checkpoint_15000.pt.gz"
    with (storage_snapshot_lock(),patch.object(chain,"SUBMISSIONS",recover.SUBMISSIONS),
          patch.object(accounting,"project_jobs",lambda:recover.public_writers(private)),
          patch.object(scan,"once",regular_file_aware_once)):
        before=chain.room()
        projected=before["projected_bytes"]+artifact["bytes"]+1024**2
        common=dict(utc=now(),sha256=artifact["sha256"],bytes=artifact["bytes"],
                    projected_bytes=projected,limit=before["limit"],verified_sha256=sha(verified))
        if not before["admitted"] or projected>before["limit"]:
            write(receipt,dict(common,status="capacity_not_admitted",path=str(src),capacity=before))
            return
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():
            temporary=dst.with_name(dst.name+f".{os.environ['SLURM_JOB_ID']}.partial")
            try:
                with src.open("rb") as incoming, temporary.open("xb") as output:
                    copyfileobj(incoming,output)
                    output.flush()
                    os.fsync(output.fileno())
                assert sha(temporary)==artifact["sha256"]
                os.link(temporary,dst)
            finally:
                temporary.unlink(missing_ok=True)
        assert sha(dst)==artifact["sha256"]
        write(receipt,dict(common,status="archived",path=str(dst),private_path=str(src)))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("audit_job")
    publish(cli.parse_args().audit_job)
