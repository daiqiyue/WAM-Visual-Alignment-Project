"""Strict whole-trainable-policy payload, including interface and optimizer IDs.

The step0 test exercises empty AdamW state only. A nonzero-step optimizer resume
is a separate gate and must not be claimed from the zero-update check.
"""
import copy
import torch
from v6.checkpoint import rng, restore_rng
from .integration import source_identity


def named_trainables(runtime):
    return {n:p for n,p in runtime.model.named_parameters() if p.requires_grad}


def optimizer_names(runtime, opt):
    by_id = {id(p):n for n,p in named_trainables(runtime).items()}
    groups = [[by_id[id(p)] for p in g['params']] for g in opt.param_groups]
    names = [n for g in groups for n in g]
    assert len(names) == len(set(names)) and set(names) == set(by_id.values())
    return groups


def payload(runtime, opt, *, step, coverage):
    assert type(step) is int and step >= 0
    own = named_trainables(runtime)
    return dict(version='v83_policy_checkpoint_v1', initialization=copy.deepcopy(runtime.initialization),
                sources=source_identity(), step=step, coverage=copy.deepcopy(coverage),
                parameters={n:p.detach().cpu().clone() for n,p in own.items()},
                optimizer=copy.deepcopy(opt.state_dict()),
                optimizer_parameter_names=optimizer_names(runtime,opt), rng=rng())


def restore(state, runtime, opt):
    """Reject interface/init/scope/source/optimizer-order mismatch before copying."""
    if state['version'] != 'v83_policy_checkpoint_v1':
        raise ValueError('Incompatible policy checkpoint version')
    if state['initialization'] != runtime.initialization:
        raise ValueError('Policy initialization/interface/scope mismatch')
    if state['sources'] != source_identity():
        raise ValueError('Policy source mismatch; use exact source snapshot')
    own = named_trainables(runtime)
    if set(state['parameters']) != set(own):
        raise ValueError('Trainable parameter set mismatch')
    if state['optimizer_parameter_names'] != optimizer_names(runtime,opt):
        raise ValueError('Optimizer parameter order mismatch')
    for name,param in own.items():
        value = state['parameters'][name]
        if value.shape != param.shape or value.dtype != param.dtype:
            raise ValueError('Parameter shape/dtype mismatch: '+name)
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite checkpoint parameter: '+name)
    with torch.no_grad():
        for name,param in own.items():
            param.copy_(state['parameters'][name])
    opt.load_state_dict(state['optimizer'])
    restore_rng(state['rng'])
    return state['step'], copy.deepcopy(state['coverage'])
