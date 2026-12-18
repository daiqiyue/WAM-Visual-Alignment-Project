"""Direct fixed-case evaluation of the spatially corroborated correction."""

from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v380_multiband_state_memory import development as deploy, operators as reference

from . import operators, screen


BASE = screen.BASE
OUT = BASE/"development"
REGISTRY = OUT/"registry.json"
ARM = next(iter(screen.ARMS))


def artifact():
    info = read(BASE/"verified.json")
    plan = screen.checked()
    assert info["results"][ARM]["passes"] and info["plan"]==plan["identity_sha256"]
    assert info["plus_inputs"]==info["optimizer_updates"]==0
    fit = Path(info["fit"])
    assert sha(fit)==info["fit_sha256"]==plan["fit_sha256"]
    return fit


class Policy(deploy.Policy):
    def action(self,current,seed):
        with patch.object(reference,"transform",operators.transform):
            return super().action(current,seed)


def freeze(job):
    deploy.freeze(job)
    registry = read(REGISTRY)
    e = registry["arms"][ARM]
    path = Path(e["path"])
    plan = read(path)
    plan["spatial_corroboration"] = "same camera and reader must trigger coarse or mid before correcting mean"
    for f in (Path(__file__),Path(operators.__file__)):
        plan["sources"][str(f)] = sha(f)
    plan["identity_sha256"] = digest({k:v for k,v in plan.items() if k!="identity_sha256"})
    write(path,plan)
    e["identity_sha256"] = plan["identity_sha256"]
    registry["identity_sha256"] = digest({k:v for k,v in registry.items() if k!="identity_sha256"})
    write(REGISTRY,registry)


@contextmanager
def branch():
    with patch.multiple(deploy,BASE=BASE,OUT=OUT,ARM=ARM,REGISTRY=REGISTRY,Policy=Policy,artifact=artifact):
        with (deploy.branch(),
              patch.multiple(deploy.SHARED.screen,PLAN=screen.PLAN,checked=screen.checked),
              patch.object(deploy.SHARED,"freeze",freeze)):
            yield


def dispatch(job,review):
    slurm_done(review)
    proof = read(BASE/"verified.json")
    completed = BASE/f"GPU_{job}/completed.json"
    assert proof["job"]==job and sha(completed)==proof["source_sha256"]
    eligible = proof["results"][ARM]["passes"]
    record = dict(job=job,source=str(completed),source_sha256=proof["source_sha256"],eligible_for_development=eligible)
    p = BASE/"verified_action_screen.json"
    if p.exists():
        assert read(p)==record
    else:
        write(p,record)
    if eligible:
        with branch():
            deploy.SHARED.dispatch(job)
    else:
        write(OUT/"not_run.json",dict(utc=now(),outcome="failed original clean action threshold"))


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="mode",required=True)
    control = commands.add_parser("dispatch")
    control.add_argument("job")
    control.add_argument("review")
    worker = commands.add_parser("score")
    worker.add_argument("arm",choices=(ARM,))
    worker.add_argument("shard",type=int)
    a = p.parse_args()
    if a.mode=="dispatch":
        dispatch(a.job,a.review)
    else:
        with branch():
            deploy.SHARED.score(a.arm,a.shard)
