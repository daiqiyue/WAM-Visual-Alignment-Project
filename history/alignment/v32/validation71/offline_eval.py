"""Same142 common diagnostics; sampled-action measurements stay in original20 logs."""
import inspect
from v20.retry1.diagnostics.validation71 import offline_eval as native
from v21.validation71.offline_eval import adapt as parent_adapt
from v21 import common as original
from .common import HERE, ROOT, SETTINGS, gate, output, read, endpoint_module

DOMAINS = ['clean', 'photometric', 'background', 'official_optical']
UNMEASURED = {'mean_'+domain+'_sampled_'+metric for domain in DOMAINS
              for metric in ['action_loss','translation_RMS','rotation_RMS','gripper_disagreement_fraction']}
UNMEASURED |= {'mean_'+domain+'_expert_sampled_action_loss' for domain in DOMAINS}


def filtered_reference(reference):
    result = {k:v for k,v in reference.items() if k not in UNMEASURED}
    result['samples'] = [{k:v for k,v in row.items() if '_sampled_' not in k} for row in reference['samples']]
    return result



def endpoint_factory(setting):
    assert setting in SETTINGS
    from v32.evaluation.evaluator import runtime, checked_load
    return runtime, checked_load


def endpoint_mode(setting):
    return endpoint_module(setting).MODE


def adapt(source):
    value = parent_adapt(source)
    old = 'Independent frozen-C0 diagnostics; actual v16/v21 target is moving clean memory, or weight0'
    assert value.count(old) == 1
    return value.replace(old, 'Independent frozen-C0 diagnostics; actual v32 target is existing native normalized expert action labels, loss-only. Memory MSE is descriptive.')


def common_scalar_parity(metrics, reference):
    assert UNMEASURED <= set(reference)
    result = native.parity(metrics, filtered_reference(reference))
    result['unmeasured_original20_sampled_action_aggregates'] = sorted(UNMEASURED)
    result['scope'] = 'All original common142 diagnostics, common20 per-window fields/aggregates exact; sampled-action metrics, including expert target endpoint MSE, only measured in original20 logs'
    return result


def main():
    from v21.resource import allocation
    allocation()
    source = adapt(inspect.getsource(native.main))
    namespace = dict(vars(native), HERE=HERE, ROOT=ROOT, SETTINGS=SETTINGS,
                     gate=gate, output=output, read=read, original=original,
                     parity=common_scalar_parity,
                     endpoint_factory=endpoint_factory, endpoint_mode=endpoint_mode)
    exec(compile(source, 'v32_same142_common_metrics_qualified336_factory', 'exec'), namespace)
    namespace['main']()


if __name__ == '__main__':
    main()
