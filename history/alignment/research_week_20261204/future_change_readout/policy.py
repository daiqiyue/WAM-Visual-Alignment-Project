"""Use the clean-fitted readout to act from the current native view, with no visual teacher."""
import numpy as np
import torch
from research_week_20261204.final_wrist_alignment.deploy import physical
from v124_future_noise_medoid.consensus import normalized_actions
from .extract import current
from .model import command,inputs

class Readout:
    def __init__(self,runtime,file,arm,instructions):
        assert runtime.teacher is None
        self.rt=runtime
        self.task_index=instructions
        with np.load(file,allow_pickle=False) as checkpoint:
            self.weights={k[len(arm)+1:]:checkpoint[k] for k in checkpoint if k.startswith(arm+'_')}
        assert set(self.weights)=={'x_mean','x_scale','encoder','action_decoder','action_mean'}
        self.projection=torch.randn((2048,32),generator=torch.Generator().manual_seed(26501)).cuda()/32**.5

    @torch.no_grad()
    def predict(self,obs,seed):
        feat,base=current(self.rt,obs,seed,self.projection)
        # The stored training descriptor and anchor use these same storage precisions.
        norm=normalized_actions(base,self.rt.adapter.stats).astype('float32')
        x=inputs(np.asarray([self.task_index[obs.instruction]]),obs.proprio[None],
                 norm[None],feat.astype(np.float16)[None])
        output,_=command(self.weights,x,norm[None])
        return physical(output[0],self.rt.adapter.stats),base
