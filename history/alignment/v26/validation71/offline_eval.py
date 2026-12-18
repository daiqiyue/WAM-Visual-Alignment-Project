"""Same142 native diagnostics; original20 common scalars, not unmeasured covariance."""
import inspect
from v20.retry1.diagnostics.validation71 import offline_eval as native
from v21.validation71.offline_eval import adapt as parent_adapt
from v21 import common as original
from .common import HERE, ROOT, SETTINGS, gate, output, read, endpoint_module

UNMEASURED = {
    'mean_clean_covariance_loss', 'mean_photometric_covariance_loss',
    'mean_background_covariance_loss', 'mean_official_optical_covariance_loss',
    'mean_clean_covariance_energy',
}


def endpoint_factory(setting):
    assert setting in SETTINGS
    from v26.evaluation.revision2.evaluator import runtime, checked_load
    return runtime, checked_load


def endpoint_mode(setting):
    return endpoint_module(setting).MODE


def adapt(source):
    value = parent_adapt(source)
    old = 'Independent frozen-C0 diagnostics; actual v16/v21 target is moving clean memory, or weight0'
    assert value.count(old) == 1
    return value.replace(old, 'Independent frozen-C0 diagnostics; actual v26 target is moving clean covariance. Memory MSE is descriptive.')


def common_scalar_parity(metrics, reference):
    assert UNMEASURED <= set(reference)
    # Original file and all per-window records are unchanged. Exclude only five
    # explicitly unmeasured aggregate diagnostics from this comparison view.
    filtered = {k: v for k, v in reference.items() if k not in UNMEASURED}
    result = native.parity(metrics, filtered)
    result['unmeasured_original20_covariance_aggregates'] = sorted(UNMEASURED)
    result['scope'] = 'All original common per-window fields and common aggregates; not covariance aggregates'
    return result


def main():
    from v21.resource import allocation
    allocation()
    source = adapt(inspect.getsource(native.main))
    namespace = dict(vars(native), HERE=HERE, ROOT=ROOT, SETTINGS=SETTINGS,
                     gate=gate, output=output, read=read, original=original,
                     parity=common_scalar_parity,
                     endpoint_factory=endpoint_factory, endpoint_mode=endpoint_mode)
    exec(compile(source, 'v26_same142_native_common_metrics_qualified336_factory', 'exec'), namespace)
    namespace['main']()


if __name__ == '__main__':
    main()
