"""Run the shared clean-only image-calibration experiment with a multiscale filter."""

from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import cv2

from v33.common import digest,now,sha,write
from v386_clean_sensor_calibration import screen as shared
from . import filter


BASE = Path(__file__).resolve().parent
PLAN = BASE/"plan.json"
READ_CHECKED = shared.checked
read = shared.read


@contextmanager
def branch():
    with patch.multiple(shared,BASE=BASE,PLAN=PLAN,filter=filter):
        yield


def freeze():
    assert not PLAN.exists()
    cv2.setNumThreads(1)
    filter.fixture()
    reference = read(shared.REFERENCE)
    paths = (Path(__file__),Path(filter.__file__),Path(shared.__file__),shared.REFERENCE,shared.MANIFEST,
             Path(reference["action_reference"]),*(BASE/s for s in (
                 "development.py","FIT_CPU.sbatch","SCREEN_GPU.sbatch","AUDIT_CPU.sbatch",
                 "DEVELOPMENT_CPU.sbatch","DEVELOPMENT_GPU.sbatch")))
    plan = dict(utc=now(),checkpoint=reference["checkpoint"],groups=reference["groups"],validation=reference["validation"],
                action_reference=reference["action_reference"],clean_margin=reference["clean_limit"],
                only_camera="external",fit_source="original clean only, no augmentation",
                gate="per task, Gaussian detail band, and tile; maximum of original calibration frames with fixed allowance",
                correction="locally chroma-protected achromatic band shrinkage with one integer RGB shift",
                gaussian_scales=filter.SCALES,tiles_per_axis=filter.TILES,optimizer_updates=0,plus_inputs=0,
                sources={str(f):sha(f) for f in paths})
    plan["identity_sha256"]=digest(plan)
    write(PLAN,plan)
    print("LOCKED_MULTISCALE_LUMINANCE",plan["identity_sha256"],flush=True)


def checked():
    with branch():
        return READ_CHECKED()


def artifact():
    with branch():
        return shared.artifact()


def train_atlas():
    with branch():
        return shared.train_atlas()


def modify(current,bounds):
    with patch.object(shared,"filter",filter):
        return shared.modify(current,bounds)


def run(mode,args):
    with branch():
        {"fit":shared.fit,"run":shared.run,"audit":shared.audit}[mode](*args)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__);cli.add_argument("mode",choices=("freeze","fit","run","audit"));cli.add_argument("args",nargs="*")
    a=cli.parse_args()
    if a.mode=="freeze":
        freeze()
    else:
        run(a.mode,a.args)
