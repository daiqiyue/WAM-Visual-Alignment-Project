"""Use the validated static-background pipeline with the selected robust atlas."""

from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from v33.common import digest, sha, write
from v367_clean_static_background import development, screen

from . import fit


BASE = fit.BASE
OUT = BASE / 'development'
PLAN = BASE / 'screen_plan.json'
ATLAS = BASE / 'clean_external_atlas.npz'


@contextmanager
def use_robust_atlas():
    receipt = fit.atlas.read(BASE / 'verified.json')
    chosen = receipt['chosen']
    assert chosen is not None and receipt['artifact_sha256'] == sha(ATLAS)
    assert receipt['stats'][chosen]['changed_contour_pixels'] == 0
    with (patch.multiple(screen, BASE=BASE, ATLAS=ATLAS, PLAN=PLAN),
          patch.object(fit.atlas, 'PLAN', fit.PLAN),
          patch.multiple(development, BASE=BASE, OUT=OUT, ARM='robust_background', REGISTRY=OUT / 'registry.json')):
        yield


def freeze():
    screen.freeze()
    plan = screen.checked()
    files = (Path(__file__), Path(fit.__file__), BASE / 'SCREEN_GPU.sbatch', BASE / 'DEVELOPMENT_CPU.sbatch',
             BASE / 'DEVELOPMENT_GPU.sbatch', Path(development.__file__))
    plan['sources'].update({str(f): sha(f) for f in files})
    plan['identity_sha256'] = digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    write(PLAN, plan)
    screen.checked()


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('freeze', 'run'):
        stages.add_parser(name)
    for name in ('audit', 'dispatch'):
        stages.add_parser(name).add_argument('job')
    score = stages.add_parser('score')
    score.add_argument('arm')
    score.add_argument('shard', type=int)
    args = parser.parse_args()
    with use_robust_atlas():
        if args.stage in ('freeze', 'run'):
            {'freeze': freeze, 'run': screen.run}[args.stage]()
        elif args.stage in ('audit', 'dispatch'):
            {'audit': screen.audit, 'dispatch': development.dispatch}[args.stage](args.job)
        else:
            development.score(args.arm, args.shard)
