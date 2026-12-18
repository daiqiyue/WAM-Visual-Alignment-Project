"""Routing, gradients and camera/time correspondence without GPU execution."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch
from torch import nn
from .readout import MultiDepthBridge, MultiLayerActionHead
from .teachers import arrange_patches

class Block(nn.Module):
    def __init__(self):
        super().__init__();self.inputs=[]
    def forward(self,x,encoder_hidden_states=None):
        self.inputs.append(x.detach().clone())
        return x+encoder_hidden_states.mean(1,keepdim=True) if encoder_hidden_states is not None else x

class FakeNative(nn.Module):
    def __init__(self):
        super().__init__();self.dummy=nn.Parameter(torch.ones(1))
        self.model=nn.Module();self.model.config=SimpleNamespace(interleave_self_attention=True)
        self.model.transformer_blocks=nn.ModuleList([Block() for _ in range(16)])
    def forward(self,memory,actions,mask,state):
        x=actions
        for i,block in enumerate(self.model.transformer_blocks):
            x=block(x,encoder_hidden_states=memory if i%2==0 else None)
        return (x*mask).sum()

class Tests(unittest.TestCase):
    def test_routes_each_depth_and_preserves_action_tokens(self):
        head=MultiLayerActionHead(FakeNative(),nn.Identity())
        memories=[torch.full((1,3,2),float(i),requires_grad=True) for i in range(8)]
        actions=torch.tensor([[[1.,2.],[3.,4.]]]);mask=torch.ones_like(actions)
        value=head(memories,actions,mask,actions[:,:1],repeats=1)
        self.assertEqual(head.routing_trace,list(range(8)))
        self.assertTrue(torch.equal(head.native.model.transformer_blocks[0].inputs[0],actions))
        value.backward()
        self.assertTrue(all(m.grad is not None and m.grad.abs().sum()>0 for m in memories))
        self.assertIsNone(head._memories)
        # Changes in the eighth depth must change the native computation.
        altered=[m.detach().clone() for m in memories];altered[-1].add_(10)
        self.assertNotEqual(float(value),float(head(altered,actions,mask,actions[:,:1],repeats=1)))

    def test_context_cleared_after_exception(self):
        head=MultiLayerActionHead(FakeNative(),nn.Identity())
        with self.assertRaises(RuntimeError):
            with head.routed([torch.zeros(1,2,2)]*8):raise RuntimeError('injected')
        self.assertIsNone(head._memories)

    def test_time_view_grid_mapping(self):
        grid=torch.empty(2,2,14,14,1)
        for t in range(2):
            for v in range(2):grid[t,v]=10*t+v
        flat=arrange_patches(grid).reshape(2,14,28,1)
        for t in range(2):
            self.assertTrue(torch.equal(flat[t,:,:14],grid[t,0]))
            self.assertTrue(torch.equal(flat[t,:,14:],grid[t,1]))

    def test_bridge_gradients_and_strict_restore(self):
        torch.manual_seed(7);bridge=MultiDepthBridge(video_dim=16,width=8,depth=4,heads=2)
        inputs=[torch.randn(1,6,16,requires_grad=True) for _ in range(8)]
        outputs=bridge(inputs)
        self.assertEqual([tuple(x.shape) for x in outputs],[(1,6,16)]*8)
        sum(x.square().mean() for x in outputs).backward()
        self.assertTrue(all(x.grad.abs().sum()>0 for x in inputs))
        clone=MultiDepthBridge(video_dim=16,width=8,depth=4,heads=2)
        clone.load_state_dict(bridge.state_dict(),strict=True)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(bridge(inputs),clone(inputs))))

def main():
    torch.set_num_threads(2)
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    path=Path(__file__).resolve().parent/'evidence/cpu_tests.json'
    path.write_text(json.dumps(dict(passed=result.wasSuccessful(),tests=result.testsRun,
                                  errors=len(result.errors),failures=len(result.failures)),indent=2)+'\n')
    if not result.wasSuccessful():raise SystemExit(1)

if __name__=='__main__':main()
