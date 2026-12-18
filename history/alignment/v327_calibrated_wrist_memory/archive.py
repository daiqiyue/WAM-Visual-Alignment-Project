"""Archive only the independently admitted wrist transform under the team cap."""

from pathlib import Path
from shutil import copyfileobj
from unittest.mock import patch
import os

from v33.common import SHARED, now, sha, write
from v94_parallel_predictive_evaluation.atomic_scan_recovery import scan
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v216_contact_direct import production as accounting
from v227_clean_metric_geometry.depth import read
from v292_capacity_recovery import run as chain
from v307_geometric_file_accounting.recover import regular_file_aware_once
from v310_private_work_capacity import recover

from . import calibration


def archive():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    checked=calibration.checked()
    verification=calibration.BASE/"verified.json"; accepted=read(verification)
    assert accepted["plan"]==checked["identity_sha256"] and accepted["selected"] and accepted["no_plus_read"]
    artifact=accepted["artifact"]; source=Path(artifact["path"])
    assert source.stat().st_size==artifact["bytes"] and sha(source)==artifact["sha256"]
    r=read(recover.SUBMISSIONS); assert all(sha(f)==h for f,h in r["sources"].items())
    assert all(sha(v["script"])==v["sha256"] for v in r["private_jobs"].values())
    receipt=calibration.BASE/"archive_receipt.json"; assert not receipt.exists()
    dest=SHARED/"assets/cosmos_visual_alignment/v327_calibrated_wrist_memory/calibration.npz"
    with (storage_snapshot_lock(),patch.object(chain,"SUBMISSIONS",recover.SUBMISSIONS),
          patch.object(accounting,"project_jobs",lambda:recover.public_writers(r["private_jobs"])),
          patch.object(scan,"once",regular_file_aware_once)):
        before=chain.room()
        ceiling=before["limit"]
        if not before["admitted"] or before["projected_bytes"]+artifact["bytes"]+1024**2>ceiling:
            write(receipt,dict(utc=now(),status="capacity_not_admitted",before=before,private_artifact=artifact))
            return
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            temp=dest.with_name(dest.name+f".{os.environ['SLURM_JOB_ID']}.partial")
            try:
                with source.open("rb") as f,temp.open("xb") as out:
                    copyfileobj(f,out)
                    out.flush();os.fsync(out.fileno())
                assert sha(temp)==artifact["sha256"]
                os.link(temp,dest)
            finally:
                temp.unlink(missing_ok=True)
        assert sha(dest)==artifact["sha256"]
        write(receipt,dict(utc=now(),status="archived",path=str(dest),sha256=artifact["sha256"],bytes=artifact["bytes"],
            before_projected=before["projected_bytes"],projected_with_new_file=before["projected_bytes"]+artifact["bytes"]+1024**2,
            limit=ceiling, source_verification_sha256=sha(verification),kept_source_for_frozen_rollout_plan=True))


if __name__=="__main__":
    archive()
