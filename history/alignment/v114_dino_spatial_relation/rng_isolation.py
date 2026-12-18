"""Isolate model-loading side effects from the policy sampling stream."""
from contextlib import contextmanager

from v6.checkpoint import restore_rng, rng


@contextmanager
def isolated_rng():
    saved = rng()
    try:
        yield
    finally:
        restore_rng(saved)
