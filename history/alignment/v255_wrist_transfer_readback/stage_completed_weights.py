"""Copy verified wrist checkpoints to course storage while retaining live paths."""

import os
from pathlib import Path
import shutil
import tempfile

from v33.common import now, sha, write
from v111_scratch_multilayer_head.common import storage_snapshot_lock
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v248_wrist_target_residual import production
from v256_completed_geometry_capacity import resume


def stage():
    slurm_done("7221851")
    active = production.OUT / "GPU_7221851"
    finished = read(active / "completed.json")
    assert finished["new_updates"] == 5000 and finished["original_clean_only"]
    assert finished["point"]["step"] == 15000 and finished["point"]["full_restore_exact"]
    points = [finished["point"]["receipt"], read(active / "checkpoint_12500_receipt.json")]
    destination = production.ASSETS / "checkpoints"
    output = Path(__file__).with_name("staged_checkpoints.json")
    assert not output.exists()
    with storage_snapshot_lock():
        capacity = resume.capacity(read(resume.PLAN), "target")
        limit = capacity["limit"]
        forecast = capacity["projected_bytes"]
        entries = []
        for receipt in points:
            source = Path(receipt["path"])
            target = destination / source.name
            assert source.parent == active and source.stat().st_size == receipt["bytes"]
            assert sha(source) == receipt["sha256"] and receipt["exact_training_resume_available"]
            entry = dict(path=str(target), source=str(source), sha256=receipt["sha256"], bytes=receipt["bytes"])
            need = ((entry["bytes"] + 4095) // 4096 + 2) * 4096
            if target.is_file():
                assert sha(target) == entry["sha256"]
                entry["status"] = "already_verified"
            elif capacity["admitted"] and forecast + need <= limit:
                destination.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=destination, prefix=".verified_checkpoint_", delete=False) as tmp:
                    temp = Path(tmp.name)
                    try:
                        with source.open("rb") as stream:
                            shutil.copyfileobj(stream, tmp)
                        tmp.flush()
                        os.fsync(tmp.fileno())
                        assert sha(temp) == entry["sha256"]
                        temp.chmod(0o644)
                        os.link(temp, target)
                    finally:
                        temp.unlink()
                assert sha(target) == entry["sha256"]
                forecast += need
                entry["status"] = "copied_and_verified"
            else:
                entry["status"] = "not_copied_capacity"
            entries.append(entry)
        write(output, dict(utc=now(), entries=entries, preflight=capacity, forecast_with_assets=forecast,
                           personal_sources_retained_for_active_evaluations=True))
    print(entries, flush=True)


if __name__ == "__main__":
    stage()
