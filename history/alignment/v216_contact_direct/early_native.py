"""Start the unchanged native-control evaluation as soon as its own checkpoint is ready."""

from argparse import ArgumentParser
import fcntl
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

from v33.common import ROOT, now, sha, write


BASE = Path(__file__).resolve().parent
OUT = BASE / "production"
RECEIPT = OUT / "early_native_dispatch.json"
SCRIPT = BASE / "EARLY_NATIVE_CPU.sbatch"
ARM = "matched_native"


def read(path):
    return json.loads(path.read_bytes())


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def scheduler(job):
    line = command("scontrol", "show", "job", "-o", job)
    assert len(line.splitlines()) == 1
    row = dict(token.split("=", 1) for token in line.split() if "=" in token)
    assert row["WorkDir"] == str(ROOT) and row["UserId"].endswith(f"({os.getuid()})")
    return row


def endpoint(trace, label, production):
    rows = [line.split("|") for line in trace.splitlines()]
    row, = [row for row in rows if row[1] == label]
    job, _, state, code, node = row
    assert (state, code) == ("COMPLETED", "0:0"), row
    file = production / f"GPU_{job}_{ARM}" / "completed.json"
    actual = read(file)
    assert (actual["job"], actual["arm"], actual["node"]) == (job, ARM, node)
    return {ARM: file}


def queue():
    assert Path.cwd() == ROOT
    with (OUT / "early_native.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        dispatch = OUT / "submission.json"
        fixed = read(dispatch)
        native = f"{fixed['training']}_0"
        original = fixed["evaluators"][ARM]
        assert scheduler(native)["ArrayTaskId"] == "0"
        before = scheduler(original)
        assert before["JobState"] == "PENDING" and before["Command"] == str(BASE / "DEVELOPMENT_CPU.sbatch")
        sources = {str(path):sha(path) for path in (Path(__file__), SCRIPT, dispatch, BASE / "development.py", BASE / "DEVELOPMENT_GPU.sbatch")}
        if RECEIPT.exists():
            record = read(RECEIPT)
            assert record["sources"] == sources and record["native_training_element"] == native
        else:
            assert before["Dependency"].startswith(f"afterok:{fixed['training']}") and "," not in before["Dependency"]
            response = command("sbatch", "--hold", "--parsable", "--kill-on-invalid-dep=yes", f"--dependency=afterok:{native}", str(SCRIPT))
            job = response.split(";")[0]
            assert job.isdigit()
            record = dict(utc=now(), job=job, native_training_element=native, original_dispatch=original,
                          original_dependency=before["Dependency"], sources=sources, rollout_contract_unchanged=True,
                          original_assets_preserved=True, matched_native_only=True)
            write(RECEIPT, record)
        job = record["job"]
        current = scheduler(job)
        assert current["Command"] == str(SCRIPT)
        target = f"afterok:{fixed['training']},afterany:{job}"
        if f"afterany:{job}" not in before["Dependency"]:
            command("scontrol", "update", f"JobId={original}", f"Dependency={target}")
        after = scheduler(original)
        assert f"afterany:{job}" in after["Dependency"] and f"afterok:{fixed['training']}" in after["Dependency"]
        if current["Priority"] == "0":
            command("scontrol", "release", job)
        record.update(original_serialized_dependency=after["Dependency"], early_dependency=scheduler(job)["Dependency"])
        write(RECEIPT, record)
        print(f"native evaluation {job} after {native}; original {original} strictly follows {job}", flush=True)


def run():
    from v216_contact_direct import development

    locked = read(RECEIPT)
    assert os.environ["SLURM_JOB_ID"] == locked["job"]
    assert all(sha(f) == h for f,h in locked["sources"].items())
    assert f"afterany:{locked['job']}" in scheduler(locked["original_dispatch"])["Dependency"]
    label = locked["native_training_element"]
    status = command("sacct", "-X", "-n", "-P", "-j", label, "-o", "JobIDRaw,JobID,State,ExitCode,NodeList")
    selected = endpoint(status, label, OUT)
    with patch.object(development, "endpoints", return_value=selected):
        development.execute(ARM, None)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("queue", "run"))
    {"queue":queue,"run":run}[parser.parse_args().stage]()
