"""Run the matched-resolution detector on the same exposed development cases."""

from argparse import ArgumentParser
import os
from pathlib import Path
from unittest.mock import patch

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from research_week_20261204.static_context_routing import live, report

from .fit import COUNTS, HERE, LIVE, PLAN


LOCK = HERE/'development_execution.json'


def freeze():
    original = read(LIVE)
    fit = read(PLAN)
    assert fit['dev_execution']==sha(LIVE) and fit['dev_cases']==len(original['cases'])==140
    sources = [Path(__file__), HERE/'LIVE.sbatch', HERE/'REPORT.sbatch', LIVE, PLAN,
               Path(live.__file__), Path(report.__file__)]
    write(LOCK,dict(original,clean_fit=sha(PLAN),source_development=sha(LIVE),
                    sources={**original['sources'],**{str(p):sha(p) for p in sources}}))
    print('Frozen matched development',sha(LOCK),flush=True)


def run(job, slot):
    fit = HERE/f'GPU_{job}'
    proof = read(fit/'verified.json')
    assert proof['counts']==COUNTS and proof['weights']==sha(fit/'weights.json') and proof['frames']==sha(fit/'frames.json')
    with patch.multiple(live, HERE=HERE, PLAN=PLAN, LOCK=LOCK, RUNS=HERE/'live'):
        live.run(job,slot)


def summarize(job):
    fit = HERE/f'GPU_{job}'
    link = fit/'frame_hashes.json'
    if not link.exists():
        os.link(fit/'frames.json',link)
    assert sha(link)==read(fit/'verified.json')['frames']
    with patch.multiple(live, HERE=HERE, PLAN=PLAN, LOCK=LOCK, RUNS=HERE/'live'), patch.multiple(
        report, HERE=HERE, PLAN=PLAN, LOCK=LOCK,
    ):
        report.archive(job)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('freeze','run','summarize'))
    parser.add_argument('job',nargs='?',type=int)
    parser.add_argument('slot',nargs='?',type=int,choices=(0,1))
    args = parser.parse_args()
    if args.mode=='freeze':
        freeze()
    elif args.mode=='run':
        assert args.job and args.slot is not None
        run(args.job,args.slot)
    else:
        assert args.job
        summarize(args.job)
