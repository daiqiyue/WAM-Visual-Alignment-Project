"""Resume an accepted clean prefix, adopting Slurm jobs even if submission replies time out."""

from argparse import ArgumentParser
from datetime import datetime, timedelta
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
from time import sleep
from unittest.mock import patch

from v33.common import now, sha, write

from . import early_native as fixed


BASE=Path(__file__).resolve().parent
OUT=BASE/"production"
RECEIPT=OUT/"direct_resume_submission.json"
ARM="matched_native"
FOLDER=BASE/"development"/ARM


def existing(name,expected,since):
    result=subprocess.run(["sacct","-X","-n","-P","-u",str(os.getuid()),"-S",since,"--name",name,
                           "-o","JobID,SubmitLine%1200"],text=True,capture_output=True,check=True)
    options=[]
    for line in result.stdout.splitlines():
        job, text=line.split("|",1)
        words=shlex.split(text)
        if words[-len(expected):]==expected and f"--job-name={name}" in words:
            options.append(job)
    if not options:
        return None
    job,=options
    return job


def reliable_submit(args,since):
    assert args[-3]==str(BASE/"DEVELOPMENT_GPU.sbatch") and args[-1]==ARM
    index=args[-2]
    name=f"v216-contact-direct-native-shard{index}"
    expected=[str(BASE/"CLAIM_RECOVERY_GPU.sbatch"),index,ARM]
    old=existing(name,expected,since)
    if old:
        return old
    cmd=["sbatch","--parsable",f"--job-name={name}",*args[:-3],*expected]
    result=subprocess.run(cmd,text=True,capture_output=True)
    if result.returncode==0:
        job=result.stdout.strip().split(";")[0]
        assert job.isdigit()
        return job
    stderr=result.stderr
    if "Socket timed out" in stderr or "temporarily unable" in stderr:
        for _ in range(6):
            sleep(4)
            job=existing(name,expected,since)
            if job:
                return job
        print(f"no accepted job for {name} after reconciliation; controller will check again",flush=True)
        return None
    if "QOSMaxSubmitJobPerUserLimit" in stderr:
        return None
    raise RuntimeError(stderr)


def queue():
    with (OUT/"direct_resume.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        active=fixed.read(FOLDER/"dispatch.json")
        assert active["jobs"]=={"0":"7216802","1":"7216961"} and active["cpu_job"]=="7216783"
        adoption=FOLDER/"socket_timeout_adoption.json"
        assert active["status"]=="adopted_existing_shard_after_submit_timeout" and fixed.read(adoption)["native_shard"]=="7216961"
        fixed_training=fixed.read(OUT/"submission.json")
        old=fixed_training["evaluators"][ARM]
        state=fixed.scheduler(old)
        assert state["JobState"]=="PENDING"
        if RECEIPT.exists():
            receipt=fixed.read(RECEIPT)
        else:
            output=fixed.command("sbatch","--hold","--parsable",str(BASE/"DIRECT_RESUME_CPU.sbatch"))
            job=output.split(";")[0]
            assert job.isdigit()
            paths=(Path(__file__),BASE/"DIRECT_RESUME_CPU.sbatch",adoption,FOLDER/"plan.json",BASE/"CLAIM_RECOVERY_GPU.sbatch")
            receipt=dict(utc=now(),job=job,old=old,adopted_native_shard="7216961",previous_dependency=state["Dependency"],
                         query_since=(datetime.now()-timedelta(seconds=60)).isoformat(timespec="seconds"),sources={str(p):sha(p) for p in paths})
            write(RECEIPT,receipt)
        job=receipt["job"]
        if f"afterany:{job}" not in state["Dependency"]:
            fixed.command("scontrol","update",f"JobId={old}",f"Dependency=afterok:{fixed_training['training']},afterany:{job}")
        assert f"afterany:{job}" in fixed.scheduler(old)["Dependency"]
        if fixed.scheduler(job)["Priority"]=="0":
            fixed.command("scontrol","release",job)
        print(job,flush=True)


def run():
    from . import development

    record=fixed.read(RECEIPT)
    assert record["job"]==os.environ["SLURM_JOB_ID"]
    assert all(sha(f)==h for f,h in record["sources"].items())
    assert fixed.read(FOLDER/"dispatch.json")["jobs"]["1"]==record["adopted_native_shard"]
    with patch.object(development,"submit",lambda args:reliable_submit(args,record["query_since"])):
        development.execute(ARM,None)


if __name__=="__main__":
    arguments=ArgumentParser(description=__doc__)
    arguments.add_argument("stage",choices=("queue","run"))
    {"queue":queue,"run":run}[arguments.parse_args().stage]()
