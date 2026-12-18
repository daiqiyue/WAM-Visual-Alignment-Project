import inspect
from v20.retry1.diagnostics.validation71 import offline_eval as native
from v21.validation71.offline_eval import adapt as parent_adapt
from v21 import common as original
from .common import HERE,ROOT,SETTINGS,gate,output,read,endpoint_mode


def endpoint_factory(setting):
    assert setting in SETTINGS
    from v27.evaluation.evaluator import runtime,checked_load
    return runtime,checked_load


def adapt(source):
    source=parent_adapt(source)
    for old,new in [
        ("assert len(own) == 336 and set(own) == set(payload['parameters'])",
         "assert len(own) == model['trainable_tensors'] and set(own) == set(payload['parameters'])"),
        ('trainable_tensors=336,','trainable_tensors=len(own),'),
        ('Independent frozen-C0 diagnostics; actual v16/v21 target is moving clean memory, or weight0',
         'Frozen-C0 VIDEO memory reference only; actual full-action policy uses moving clean targets or weight0, not a frozen-C0 action expert')]:
        assert source.count(old)==1;source=source.replace(old,new)
    return source


def main():
    from v21.resource import allocation
    allocation();source=adapt(inspect.getsource(native.main))
    namespace=dict(vars(native),HERE=HERE,ROOT=ROOT,SETTINGS=SETTINGS,gate=gate,output=output,read=read,
        original=original,endpoint_factory=endpoint_factory,endpoint_mode=endpoint_mode)
    exec(compile(source,'v27_same142_native_metrics_full_parameter_count_and_factory_only','exec'),namespace)
    namespace['main']()


if __name__=='__main__':main()
