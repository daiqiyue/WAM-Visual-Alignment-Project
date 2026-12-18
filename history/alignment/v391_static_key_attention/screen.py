"""Pre-lock clean-only spatial support, then reuse the frozen native-action screen."""

from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from v33.common import digest, now, sha, write
from v390_directional_camera_attention import attention as parent_attention
from v390_directional_camera_attention import screen as parent
from .attention import ARM, BLOCKS, FRACTIONS, ATLAS, ATLAS_RECEIPT, attenuate, bank, fixture


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
RUN_ARMS = (ARM,)
read, gallery = parent.read, parent.gallery
CHECKED = parent.checked


def freeze():
    assert not PLAN.exists()
    fixture()
    reference = parent.checked()
    support = {instruction: int(np.count_nonzero(values)) for instruction, values in bank().items()}
    instruction = parent.observation(reference['fixture'])['instruction']
    assert support[instruction] > 0
    files = (Path(__file__), BASE / 'attention.py', BASE / 'development.py', ATLAS, ATLAS_RECEIPT,
             parent.PLAN, Path(parent.__file__), Path(parent_attention.__file__), *sorted(BASE.glob('*.sbatch')))
    p = {key: reference[key] for key in ('checkpoint', 'fixture', 'validation', 'input_hashes',
                                       'optimizer_updates', 'plus_inputs_for_selection', 'clean_tolerance',
                                       'required_clean_successes')}
    p.update(utc=now(), blocks=BLOCKS, fractions=FRACTIONS,
             camera_route='external current static keys to both current query views',
             fit='frozen prior original-clean training support, continuous coverage at least 0.5',
             support_keys=support, fixture_static_keys=support[instruction],
             sources={str(f): sha(f) for f in files})
    p['identity_sha256'] = digest(p)
    write(PLAN, p)
    print('LOCKED_STATIC_VIDEO_KEYS', p['identity_sha256'], support, flush=True)


@torch.no_grad()
def memory(runtime, current, seed, arm, fraction, trace=None):
    assert arm == ARM
    with attenuate(runtime.e.transformer, current.instruction, fraction, trace):
        return parent.native.memory(runtime, current, seed)


def write_screen_result(path, value):
    if Path(path).name == 'intervention_check.json':
        value = dict(value, selected_rows=392, external_keys=checked()['fixture_static_keys'])
    write(path, value)


@contextmanager
def branch():
    with patch.multiple(parent, BASE=BASE, PLAN=PLAN, ARM=ARM, FRACTIONS=FRACTIONS,
                        memory=memory, write=write_screen_result):
        yield


def checked():
    with branch():
        return CHECKED()


def audit(job):
    with branch():
        parent.audit(job)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'run', 'audit'))
    cli.add_argument('job', nargs='?')
    args = cli.parse_args()
    if args.stage == 'freeze':
        freeze()
    elif args.stage == 'audit':
        audit(args.job)
    else:
        with branch():
            parent.run()
