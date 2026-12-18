"""Automatically score only a genuinely larger strict clean comparison."""
from argparse import ArgumentParser
import fcntl
from pathlib import Path
from unittest.mock import patch

from v33.common import now,sha,write
from v110_key_selected_evaluation.dispatch_ood import submit
from v174_clean_motion_onset_pairs import audit,probe

from .collect import BASE,read

PLAN=BASE/'paired_plan.json'


def admit():
    with (BASE/'expanded_dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dst=BASE/'expanded_submission.json';assert not dst.exists()
        prior=BASE/'verified.json';evidence=read(prior);plan=read(PLAN)
        assert sha(prior)==plan['expanded_evidence']
        old=evidence['old_counts']['validation']['pairs'];new=evidence['new_counts']['validation']['pairs']
        if new<=old:
            write(dst,dict(utc=now(),status='no_new_strict_validation_pairs',earlier=old,current=new));return
        gpu=submit([str(BASE/'EXPANDED_GPU.sbatch')]); assert gpu
        cpu=submit([f'--dependency=afterok:{gpu}',str(BASE/'EXPANDED_AUDIT.sbatch'),gpu]);assert cpu
        write(dst,dict(utc=now(),status='submitted',earlier=old,current=new,gpu=gpu,audit=cpu,plan=sha(PLAN)))


def main(mode,job):
    results=BASE/'expanded';results.mkdir(exist_ok=True)
    if mode=='admit':
        admit()
    elif mode=='gpu':
        with patch.multiple(probe,BASE=results,PLAN=PLAN):probe.main()
    else:
        with patch.multiple(audit,BASE=results,PLAN=PLAN):audit.verify(job)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('mode',choices=('admit','gpu','audit'));p.add_argument('--job');a=p.parse_args();main(a.mode,a.job)
