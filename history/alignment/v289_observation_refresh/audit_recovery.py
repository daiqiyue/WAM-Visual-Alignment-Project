"""Audit the immutable four-step protocol with explicit completed replacement jobs."""

from argparse import ArgumentParser
import subprocess
from unittest.mock import patch

from v227_clean_metric_geometry.depth import read

from . import closed_loop as scoring


def audit(clean, initial_array, replacements):
    recovery = dict(entry.split("=",1) for entry in replacements)
    assert recovery and set(recovery) <= {str(i) for i in range(1,7)}
    actual = {str(i): recovery.get(str(i), f"{initial_array}_{i}") for i in range(1,7)}
    requested = {f"{initial_array}_{i}": actual[str(i)] for i in range(1,7)}
    requested[clean] = clean
    ordinary = scoring.slurm_done

    def check(job):
        ordinary(requested[job])

    for i, job in ((0,clean),*((i,actual[str(i)]) for i in range(1,7))):
        raw = subprocess.check_output(["sacct","-X","-n","-P","-j",job,"-o","JobID,JobIDRaw,State,ExitCode"],text=True)
        display, job_id, state, code = raw.strip().split("|")
        assert display == job and (state,code) == ("COMPLETED","0:0"), raw
        completed = read(scoring.OUT/f"shard{i}/completed.json")
        assert completed["job"] == job_id and len(completed["results"]) == 20
    with patch.object(scoring,"slurm_done",check):
        scoring.audit(clean,initial_array)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("clean")
    cli.add_argument("initial_array")
    cli.add_argument("replacements",nargs="+")
    cfg = cli.parse_args()
    audit(cfg.clean,cfg.initial_array,cfg.replacements)
