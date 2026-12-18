"""Reuse unchanged verified update/restore routines for a separate warm-start arm."""
from argparse import Namespace
import inspect
import torch
from v6 import train as core
from v6.data import Windows
from .runtime import BASE,WarmRuntime,write

def checked_runtime(out,mode,seed):
    runtime=WarmRuntime(out,mode,seed)
    item=Windows('train').get(0);head=runtime.model.action_model
    runtime.model.eval()
    with torch.no_grad():
        features,_=runtime.action_conditioning_pass(item['current'],81)
        memories=runtime.memories(features,item['current'])
        assert all(torch.equal(m,features[17]) for m in memories)
        state=torch.from_numpy(item['state'])[None].cuda().to(head.native.dtype)
        torch.manual_seed(82);torch.cuda.manual_seed_all(82)
        with head.routed([features[17]]*8):
            expected=head.native.predict_action(features[17],state)
        torch.manual_seed(82);torch.cuda.manual_seed_all(82)
        actual=head.predict_action(memories,state)
        assert torch.equal(expected,actual), 'Residual readout changed native C0 sampling'
        write(out/'initial_parity.json',dict(passed=True,memory_exact=True,
            normalized_action_max_abs_difference=float((expected-actual).abs().max()),
            native_BF16_noise=True,layers=list(runtime.required_layers)))
    return runtime

def optimizer(runtime):
    return torch.optim.AdamW([p for p in runtime.model.parameters() if p.requires_grad],
                            lr=1e-5,betas=(.9,.95),weight_decay=1e-8)

def main():
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    core.BASE=BASE;core.Runtime=checked_runtime;core.optimizer_for=optimizer
    # Adapt only the inherited diagnostic to a partially frozen action head.
    source=inspect.getsource(core.update)
    old='head_param=next(runtime.model.action_model.parameters())'
    new='head_param=next(p for p in runtime.model.action_model.parameters() if p.requires_grad)'
    assert source.count(old)==1
    exec(compile(source.replace(old,new),'v7_diagnostic_adapter','exec'),core.__dict__)
    original_write=core.write
    def accurate_write(path,value):
        if path.name=='protocol.json':
            value.update(head_lr=1e-5,video_or_method_lr=1e-5,
                         action_update='C0 frozen base plus rank8 attentionLoRA and residual multi-depth adapters',
                         independent_of_scratch_head=True)
        original_write(path,value)
    core.write=accurate_write
    for mode in ['warm_dinov2','warm_theia']:
        core.run(Namespace(label='smoke64_attempt1',seed=0,updates=64,
                           resume=None,small_fit=False,weight=.1),mode)

if __name__=='__main__':main()
