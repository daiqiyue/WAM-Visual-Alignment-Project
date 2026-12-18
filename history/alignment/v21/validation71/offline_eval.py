"""Reuse the actual142 native validator, changing only endpoint factory and scope."""
import inspect
from v20.retry1.diagnostics.validation71 import offline_eval as native
from .common import SETTINGS, HERE, ROOT, gate, output, read, original


def endpoint_factory(setting):
    if setting == 'old_aug':
        from v16.evaluation.evaluator import runtime, checked_load
    else:
        from v21.evaluation.evaluator import runtime, checked_load
    return runtime, checked_load


def endpoint_mode(setting):
    return 'native_official_memory' if setting == 'new_memory' else 'native_official_aug'


def adapt(source):
    old_factory = """        if args.setting == SETTINGS[0]:
            from v16.evaluation.evaluator import runtime as factory, checked_load
        else:
            from v20.retry1.evaluation.evaluator import runtime as factory, checked_load
        runtime = factory(destination, 'native_official_memory', 0, inference=False)"""
    new_factory = """        factory, checked_load = endpoint_factory(args.setting)
        runtime = factory(destination, endpoint_mode(args.setting), 0, inference=False)"""
    old_scope = """        if args.setting == SETTINGS[0]:
            metrics['teacher_target_scope'] = reference['teacher_target_scope']
            metrics['additional_fixed_C0_scope'] = 'Independent frozen-C0 diagnostics; actual baseline training used moving clean targets'
            metrics.pop('mean_training_target_memory_error', None)"""
    new_scope = """        metrics['teacher_target_scope'] = reference['teacher_target_scope']
        metrics['additional_fixed_C0_scope'] = 'Independent frozen-C0 diagnostics; actual v16/v21 target is moving clean memory, or weight0'
        metrics.pop('mean_training_target_memory_error', None)"""
    for old, new in [(old_factory, new_factory), (old_scope, new_scope)]:
        assert source.count(old) == 1
        source = source.replace(old, new)
    return source


def main():
    from v21.resource import allocation
    allocation()
    source = adapt(inspect.getsource(native.main))
    # Parent package deliberately retained: its qualified .data is reused byte-for-byte.
    namespace = dict(vars(native), SETTINGS=SETTINGS, HERE=HERE, ROOT=ROOT,
        gate=gate, output=output, read=read, original=original,
        endpoint_factory=endpoint_factory, endpoint_mode=endpoint_mode)
    exec(compile(source, 'v21_same142_validator_only_endpoint_factory_and_target_scope', 'exec'), namespace)
    namespace['main']()


if __name__ == '__main__':
    main()
