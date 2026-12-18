"""Unchanged native142 validator; reuse qualified DANN restoration/removal."""
import inspect
from v20.retry1.diagnostics.validation71 import offline_eval as native
from v21.validation71.offline_eval import adapt
from v21 import common as original
from .common import HERE, ROOT, SETTINGS, gate, output, read, endpoint_module


def endpoint_factory(setting):
    if setting == SETTINGS[0]:
        from v25.evaluation import evaluator
    else:
        from v25.strength3x.evaluation import evaluator

    def checked_load(path, value):
        payload = evaluator.checked_load(path, value)
        # The unchanged native validator compares all336 deployed policy tensors.
        # The qualified loader already checked all342, then removed the six head
        # tensors. Filter only this returned comparison view, never the file.
        assert len(payload['parameters']) == 342
        policy = {n: p for n, p in payload['parameters'].items()
                  if not n.startswith('domain_alignment_head.')}
        assert len(policy) == 336
        return dict(payload, parameters=policy)

    return evaluator.runtime, checked_load


def endpoint_mode(setting):
    return endpoint_module(setting).MODE


def main():
    from v21.resource import allocation
    allocation()
    source = adapt(inspect.getsource(native.main))
    namespace = dict(vars(native), HERE=HERE, ROOT=ROOT, SETTINGS=SETTINGS,
                     gate=gate, output=output, read=read, original=original,
                     endpoint_factory=endpoint_factory, endpoint_mode=endpoint_mode)
    exec(compile(source, 'v25_unchanged142_validation_qualified_DANN_policy_factory', 'exec'), namespace)
    namespace['main']()


if __name__ == '__main__':
    main()
