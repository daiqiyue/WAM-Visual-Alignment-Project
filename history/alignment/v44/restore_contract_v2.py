"""Distinguish an external starting checkpoint from our final restore test."""
from pathlib import Path
from .common import BASE, MODE


def location(arm, stage):
    return BASE / 'outputs' / f'{arm}_{stage}_attempt1' / MODE / 'seed0'


def check_restore(path, step, opt, *, start, target, resume, out):
    assert opt is not None, 'Every training restore must restore optimizer and RNG'
    path = Path(path).absolute()
    if path == (Path(out) / 'latest.pt').absolute():
        assert step == target, (step, target)
        return 'internal_endpoint_test'
    assert resume is not None and path == Path(resume).absolute(), str(path)
    assert step == start, (step, start)
    return 'external_resume'
