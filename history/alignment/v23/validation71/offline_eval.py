"""Reuse qualified142 validator with the new exact-identity deployment factory only."""
import inspect
from v20.retry1.diagnostics.validation71 import offline_eval as native
from v21.validation71.offline_eval import adapt
from .common import SETTINGS,HERE,ROOT,gate,output,read,original,MODE


def endpoint_factory(setting):
    assert setting in SETTINGS
    from v23.evaluation.evaluator import runtime,checked_load
    return runtime,checked_load


def endpoint_mode(setting):
    assert setting in SETTINGS
    return MODE


def main():
    from v21.resource import allocation
    allocation()
    source=adapt(inspect.getsource(native.main))
    namespace=dict(vars(native),SETTINGS=SETTINGS,HERE=HERE,ROOT=ROOT,gate=gate,output=output,
        read=read,original=original,endpoint_factory=endpoint_factory,endpoint_mode=endpoint_mode)
    exec(compile(source,'v23_same142_validator_only_balanced_endpoint_factory','exec'),namespace)
    namespace['main']()


if __name__=='__main__':main()
