"""Verify shared assets once and reserve the bounded evaluation artifact size."""

import fcntl
from pathlib import Path
import subprocess

from continue_native import filehash, write
from evaluate import COHORT, HERE, PLAN
from gate import ROOT, TEAM
from panel import CAP, DESTINATION, RESERVATION, TRANSPORT
from restart_registry import SOURCE_ARCHIVE, read


def prepare():
    plan, cohort = read(PLAN), read(COHORT)
    assert filehash(COHORT) == plan["cohort_sha256"] and cohort["protected_cases_read"] == 0
    checksum = filehash(SOURCE_ARCHIVE)
    assert checksum == cohort["archive_sha256"]
    groups = [plan["panel"][i::13] for i in range(13)]
    assert all(len(group) == 4 for group in groups)
    with (ROOT / "alignment/v107_action_key_main/storage.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        size = int(subprocess.check_output(["du", "-sx", "-B1", str(TEAM)], text=True).split()[0])
        assert size + RESERVATION < CAP, (size, RESERVATION, CAP)
        DESTINATION.mkdir(mode=0o750, exist_ok=True)
        source = [Path(__file__), PLAN, HERE / "panel.py", HERE / "panel.sbatch", HERE / "verify.py"]
        write(TRANSPORT, dict(verified_archive_sha256=checksum, reserved_bytes=RESERVATION, shared_bytes=size,
                              cap=CAP, protected_cases_read=0, shards=groups,
                              asset_path=str(DESTINATION), sources={str(p): filehash(p) for p in source}))
    print(f"Verified archive and fit 52 cases within the storage limit, {size} + {RESERVATION} < {CAP}.", flush=True)


if __name__ == "__main__":
    prepare()
