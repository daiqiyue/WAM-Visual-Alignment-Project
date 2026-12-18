"""Deploy each matched reader mask with independent clean and Plus accounting."""

from argparse import ArgumentParser
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

from v33.common import digest, now, sha, write
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v380_multiband_state_memory import development as deploy, operators

from . import screen


BASE = screen.BASE


def artifact(arm):
    proof = read(BASE/"verified.json")
    plan = screen.checked()
    assert proof["results"][arm]["passes"] and proof["plan"] == plan["identity_sha256"]
    assert proof["plus_inputs"] == proof["optimizer_updates"] == 0
    bank = Path(plan["calibration"])
    assert sha(bank) == proof["fit_sha256"] == plan["calibration_sha256"]
    return bank


class Policy(deploy.Policy):
    def __init__(self,runtime,arm):
        super().__init__(runtime,arm)
        self.readers = screen.READERS[arm]
        assert tuple(read(deploy.OUT/arm/"plan.json")["active_action_readers"]) == self.readers

    def action(self,current,seed):
        with patch.object(operators,"transform",partial(operators.transform,readers=self.readers)):
            return super().action(current,seed)


def freeze(arm,job):
    deploy.freeze(job)
    registry = read(deploy.REGISTRY)
    e = registry["arms"][arm]
    path = Path(e["path"])
    plan = read(path)
    plan["active_action_readers"] = screen.READERS[arm]
    plan["sources"][str(Path(__file__))] = sha(__file__)
    plan["identity_sha256"] = digest({k:v for k,v in plan.items() if k!="identity_sha256"})
    write(path,plan)
    e["identity_sha256"] = plan["identity_sha256"]
    registry["identity_sha256"] = digest({k:v for k,v in registry.items() if k!="identity_sha256"})
    write(deploy.REGISTRY,registry)


@contextmanager
def branch(arm):
    root = BASE/arm
    out = root/"development"
    with patch.multiple(deploy,BASE=root,OUT=out,ARM=arm,REGISTRY=out/"registry.json",
                        Policy=Policy,artifact=partial(artifact,arm)):
        with (deploy.branch(),
              patch.multiple(deploy.SHARED.screen,PLAN=screen.PLAN,checked=screen.checked),
              patch.object(deploy.SHARED,"freeze",partial(freeze,arm))):
            yield


def dispatch(arm,job,review):
    slurm_done(review)
    proof = read(BASE/"verified.json")
    source = BASE/f"GPU_{job}/completed.json"
    assert proof["job"]==job and proof["source_sha256"]==sha(source)
    root = BASE/arm
    root.mkdir(exist_ok=True)
    eligible = proof["results"][arm]["passes"]
    if not eligible:
        write(root/"development/not_run.json",dict(utc=now(),outcome="failed original clean action screen"))
        return
    file = root/"verified_action_screen.json"
    # Controller retries use the same verified inputs and preserve the existing registry.
    record = dict(job=job,source=str(source),source_sha256=proof["source_sha256"],eligible_for_development=True)
    if file.exists():
        assert read(file)==record
    else:
        write(file,record)
    for name in ("verified.json","DEVELOPMENT_CPU.sbatch","DEVELOPMENT_GPU.sbatch"):
        link = root/name
        if not link.exists():
            link.symlink_to(Path("..")/name)
        assert link.resolve()==(BASE/name).resolve()
    with branch(arm):
        deploy.SHARED.dispatch(job)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode",required=True)
    control = commands.add_parser("dispatch")
    control.add_argument("arm",choices=screen.READERS)
    control.add_argument("job")
    control.add_argument("review")
    worker = commands.add_parser("score")
    worker.add_argument("arm",choices=screen.READERS)
    worker.add_argument("shard",type=int)
    a = parser.parse_args()
    if a.mode=="dispatch":
        dispatch(a.arm,a.job,a.review)
    else:
        with branch(a.arm):
            deploy.SHARED.score(a.arm,a.shard)
