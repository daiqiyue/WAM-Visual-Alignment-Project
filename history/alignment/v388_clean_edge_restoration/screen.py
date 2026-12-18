"""Reuse the frozen original-data calibration and scoring pipeline for edge restoration."""

from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import cv2

from v33.common import digest,now,sha,write
from v387_multiscale_luminance import screen as shared
from . import filter


BASE=Path(__file__).resolve().parent
PLAN=BASE/"plan.json"
read=shared.read


@contextmanager
def branch():
    with patch.multiple(shared,BASE=BASE,PLAN=PLAN,filter=filter):
        yield


def freeze():
    assert not PLAN.exists()
    cv2.setNumThreads(1);filter.fixture()
    reference=read(shared.shared.REFERENCE)
    paths=(Path(__file__),Path(filter.__file__),Path(shared.__file__),Path(shared.shared.__file__),
           shared.shared.REFERENCE,shared.shared.MANIFEST,Path(reference["action_reference"]),
           *(BASE/s for s in ("development.py","FIT_CPU.sbatch","SCREEN_GPU.sbatch","AUDIT_CPU.sbatch",
                              "DEVELOPMENT_CPU.sbatch","DEVELOPMENT_GPU.sbatch")))
    p=dict(utc=now(),checkpoint=reference["checkpoint"],groups=reference["groups"],validation=reference["validation"],
           action_reference=reference["action_reference"],clean_margin=reference["clean_limit"],
           only_camera="external",fit_source="original clean only, no augmentation",optimizer_updates=0,plus_inputs=0,
           gate="two fine/coarse aligned-gradient statistics above same task and same tile clean maxima plus fixed margins",
           operation="gain-controlled luminance edge restoration at large trusted edges; exact RGB differences preserved",
           gaussian_scales=filter.SCALES,tiles_per_axis=filter.TILES,sources={str(f):sha(f) for f in paths})
    p["identity_sha256"]=digest(p);write(PLAN,p);print("LOCKED_CLEAN_EDGE_RESTORATION",p["identity_sha256"],flush=True)


def checked():
    with branch():
        return shared.checked()


def artifact():
    with branch():
        return shared.artifact()


def train_atlas():
    with branch():
        return shared.train_atlas()


def modify(current,bounds):
    with branch():
        return shared.modify(current,bounds)


def execute(mode,args):
    with branch():
        shared.run(mode,args)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("mode",choices=("freeze","fit","run","audit"));p.add_argument("args",nargs="*")
    a=p.parse_args();freeze() if a.mode=="freeze" else execute(a.mode,a.args)
