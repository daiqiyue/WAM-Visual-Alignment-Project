"""Verify and deploy the clean-calibrated connected-support gate."""

from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from v33.common import digest, now, sha, write
from v367_clean_static_background import development, screen
from v368_clean_robust_background import pipeline as robust

from . import fit


BASE = fit.BASE
OUT = BASE / 'development'
PLAN = BASE / 'screen_plan.json'
ARM = 'coherent_background'


def training_bank():
    receipt=fit.atlas.read(fit.THRESHOLDS)
    assert receipt['plan_sha256']==sha(fit.PLAN) and receipt['no_plus_inputs']
    assert receipt['training_episodes']==308 and receipt['validation_episodes']==71
    with np.load(robust.ATLAS,allow_pickle=False) as data:
        instructions=data['instructions'].tolist()
    fit_rows=fit.frozen_bank()
    return {prompt:(*row,receipt['threshold_pixels'][str(task)])
            for task,(prompt,row) in enumerate(zip(instructions,fit_rows,strict=True))}


def modify(current,bank):
    entry=bank.get(current.instruction)
    if entry is None:
        return current,0
    adjusted,mask=fit.atlas.project(current.image,*entry[:3])
    selected=fit.gate(mask,entry[3])
    count=int(selected.sum())
    if count==0:
        return current,0
    corrected=current.image.copy()
    corrected[selected]=adjusted[selected]
    return screen.CurrentObservation(corrected,current.wrist_image,current.proprio,current.instruction),count


def freeze():
    with robust.use_robust_atlas():
        original=screen.checked()
    bank=training_bank()
    assert len(bank)==10 and min(v[3] for v in bank.values())>=fit.MINIMUM_AREA
    paths=(Path(__file__),Path(fit.__file__),fit.PLAN,fit.THRESHOLDS,robust.PLAN,robust.ATLAS,
           Path(screen.__file__),Path(development.__file__),*(BASE/f for f in
              ('SCREEN_GPU.sbatch','DEVELOPMENT_CPU.sbatch','DEVELOPMENT_GPU.sbatch')))
    source={**original['sources'], **{str(f):sha(f) for f in paths}}
    p={k:v for k,v in original.items() if k not in ('identity_sha256','utc','sources')}
    p.update(utc=now(),parent=original['identity_sha256'],sources=source,
             rule='connected support from frozen task-specific original-clean thresholds')
    p['identity_sha256']=digest(p)
    assert not PLAN.exists()
    write(PLAN,p)


@contextmanager
def branch():
    cv2.setNumThreads(1)
    with (patch.multiple(screen,BASE=BASE,ATLAS=robust.ATLAS,PLAN=PLAN,train_atlas=training_bank,modify=modify),
          patch.multiple(development,BASE=BASE,OUT=OUT,ARM=ARM,REGISTRY=OUT/'registry.json')):
        screen.checked()
        yield


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='stage',required=True)
    for stage in ('freeze','run'):
        sub.add_parser(stage)
    for stage in ('audit','dispatch'):
        sub.add_parser(stage).add_argument('job')
    scoring=sub.add_parser('score')
    scoring.add_argument('arm')
    scoring.add_argument('shard',type=int)
    a=cli.parse_args()
    if a.stage=='freeze':
        freeze()
    else:
        with branch():
            if a.stage=='run':
                screen.run()
            elif a.stage in ('audit','dispatch'):
                {'audit':screen.audit,'dispatch':development.dispatch}[a.stage](a.job)
            else:
                development.score(a.arm,a.shard)
