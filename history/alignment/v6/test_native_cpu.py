"""True native-head routing parity on tiny synthetic memories, CPU only."""
import json
from pathlib import Path
import sys
import torch
from omegaconf import OmegaConf

BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT/'phase1/vendor/DiT4DiT'))
from DiT4DiT.model.modules.action_model.ActionDiT import FlowmatchingActionHead
from .readout import MultiLayerActionHead

def main():
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    config=OmegaConf.load(ROOT/'phase1/assets/mondo-robotics/dit4dit-model/dit4dit_libero/config.yaml')
    torch.manual_seed(6000)
    native=FlowmatchingActionHead(config).float().eval()
    memory=torch.randn(1,6,2048);state=torch.randn(1,1,16)
    with torch.no_grad():
        torch.manual_seed(81);original=native.predict_action(memory,state)
        head=MultiLayerActionHead(native,torch.nn.Identity()).eval()
        torch.manual_seed(81);routed=head.predict_action([memory]*8,state)
    assert torch.equal(original,routed),'Repeated-memory routing changed native positions/protocol'
    assert head.routing_trace==list(range(8))*4
    memories=[torch.randn(1,6,2048,requires_grad=True) for _ in range(8)]
    actions=torch.randn(1,8,8);mask=torch.zeros_like(actions);mask[:,:,:7]=1
    loss=head(memories,actions,mask,state,repeats=1)
    grads=torch.autograd.grad(loss,memories)
    norms=[float(g.norm()) for g in grads]
    assert all(n>0 for n in norms)
    result=dict(passed=True,actual_native_action_head=True,action_parameters=sum(p.numel() for p in native.parameters()),
                parity_max_abs_difference=float((original-routed).abs().max()),
                identical_native_positions_state_horizon_and_sampler=True,
                eight_depth_gradient_norms=norms,routing=head.routing_trace,
                test_scope='tiny synthetic memories; no GPU and no actual policy-control measurement')
    (BASE/'evidence/native_head_cpu_test.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
