"""Expand only provable shared-parameter aliases omitted by safetensors serialization."""
from collections import defaultdict
from types import MethodType
import torch
from safetensors import safe_open
from v48 import teacher as original
RAW_BUILD=original.build_meta


def groups(module):
    result=defaultdict(list)
    for name,value in list(module.named_parameters(remove_duplicate=False))+list(module.named_buffers(remove_duplicate=False)):
        result[id(value)].append(name)
    return list(result.values())


def expand(module,state):
    expected=module.state_dict();assert not set(state)-set(expected),set(state)-set(expected)
    expanded=dict(state);aliases={}
    for names in groups(module):
        present=[n for n in names if n in state]
        for name in names:
            if name not in expected or name in expanded:continue
            assert present,('Missinguntiedweight;cannotinvent',name)
            source=present[0];expanded[name]=state[source];aliases[name]=source
    assert set(expanded)==set(expected),(set(expected)-set(expanded))
    return expanded,aliases


def build_meta():
    modules,config=RAW_BUILD()
    for component,module in modules.items():
        load=module.load_state_dict
        def make_load(bound):
            def alias_load(self,state_dict,strict=True,assign=False):
                assert strict,'No permissiveweightloading'
                full,aliases=expand(self,state_dict)
                result=bound(full,strict=True,assign=assign)
                assert not result.missing_keys and not result.unexpected_keys
                for name,source in aliases.items():
                    first=self.get_parameter(name);second=self.get_parameter(source)
                    assert first is second and first.data_ptr()==second.data_ptr(),(name,source)
                self.reconstructed_weight_aliases=aliases
                return result
            return alias_load
        module.load_state_dict=MethodType(make_load(load),module)
    return modules,config


def inspect_header():
    modules,config=build_meta();selected={}
    with safe_open(original.ASSET/'model.safetensors',framework='pt',device='cpu') as f:
        for component,module in modules.items():
            prefix='model.da3.'+component+'.';names={k[len(prefix):]:k for k in f.keys() if k.startswith(prefix)}
            shapes={key:tuple(f.get_slice(value).get_shape()) for key,value in names.items()}
            expanded,aliases=expand(module,shapes);expected=module.state_dict()
            assert all(expanded[name]==tuple(value.shape) for name,value in expected.items())
            selected[component]=dict(prefix=prefix,tensors=len(names),expected_state_dict_keys=len(expected),parameters=sum(p.numel() for p in module.parameters()),reconstructed_aliases=aliases)
    assert len(selected['head']['reconstructed_aliases'])==6 and not selected['backbone']['reconstructed_aliases']
    return dict(config=config,components=selected,source='Depth-onlyrelativeanyview backbone+fullDualDPThead; sharedLNaliasesrestoredbyidentity, no invented orrandomweights; no metric/pose/GS.')


def regression():
    shared=torch.nn.LayerNorm(32);model=torch.nn.Module();model.blocks=torch.nn.ModuleList([shared]*4)
    state={'blocks.0.weight':torch.arange(32,dtype=torch.float32),'blocks.0.bias':-torch.arange(32,dtype=torch.float32)}
    full,aliases=expand(model,state);assert len(aliases)==6
    model.load_state_dict(full,strict=True,assign=True)
    assert all(block.weight is model.blocks[0].weight and block.bias is model.blocks[0].bias for block in model.blocks)
    assert torch.equal(model.blocks[3].weight,state['blocks.0.weight'])
    bad=dict(state);bad.pop('blocks.0.weight')
    try:expand(model,bad)
    except AssertionError:pass
    else:raise AssertionError('Mustrejectactualmissingweight')
    return dict(shared_aliases_reconstructed_exactly=True,missing_untied_weight_rejected=True,random_weight_fallback=False)


def install():
    original.build_meta=build_meta;original.inspect_header=inspect_header
