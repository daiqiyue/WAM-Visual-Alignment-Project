"""Same startup parity and initialization metadata as actual v9 training."""
from v9.train import runtime_factory


def runtime(out, mode, seed=0, inference=False):
    return runtime_factory(out, mode, seed)
