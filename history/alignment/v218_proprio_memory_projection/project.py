"""Project one disputed view toward current measured proprioception."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from v217_visual_proprio_reliability.fit import AXES,VIEWS
from v217_visual_proprio_reliability.probe import DIM,TILES,layout,targets


RMS_LIMIT = .08
REALIZED_RMS_LIMIT = .10
REG = 1e-4
CHANNELS = 2048


def current(memory,view):
    assert memory.shape==(1,784,CHANNELS)
    return memory.reshape(2,14,2,14,CHANNELS)[0,:,view]


@dataclass
class Decoder:
    center: torch.Tensor
    readout: torch.Tensor
    bias: torch.Tensor
    scale: torch.Tensor
    cutoff: float
    slopes: torch.Tensor
    regularized_gram: torch.Tensor


class Projection:
    def __init__(self,random_projection,fit):
        self.random_projection = random_projection
        self.decoders = []
        bounds = torch.tensor([h*w for h in TILES for w in TILES],device=random_projection.device)
        for name in VIEWS:
            center,spread,bias,coefs,scale,cutoff = fit[name]
            pick = AXES[name]
            scale = scale[pick]
            readout = coefs[:,pick]/spread[:,None]
            native_slopes = torch.einsum("cd,pkd->pkc",random_projection,
                                         readout.T.reshape(len(pick),16,DIM)).permute(1,2,0)
            native_slopes = native_slopes/scale[None,None,:]
            gram = torch.einsum("pci,pcj,p->ij",native_slopes,native_slopes,bounds.float().reciprocal())
            diagonal = gram.diag().mean().clamp_min(1e-8)*REG
            gram = gram + diagonal*torch.eye(len(pick),device=gram.device)
            self.decoders.append(Decoder(center,readout,bias[pick],scale,float(cutoff),native_slopes/bounds[:,None,None],gram))

    def discrepancies(self,memory,measurement):
        x = layout(memory,self.random_projection)
        return [
            ((x[index]-d.center)@d.readout + d.bias - measurement[AXES[name]])/d.scale
            for index,(name,d) in enumerate(zip(VIEWS,self.decoders,strict=True))
        ]

    def __call__(self,memories,proprio):
        assert len(memories)==8
        memory = memories[0]
        measurement = torch.as_tensor(targets(proprio),device=memory.device)
        differences = self.discrepancies(memory,measurement)
        before = [float(r.square().mean().sqrt()) for r in differences]
        if not np.isfinite(before).all():
            return memories,dict(triggered=None,executed=False,reason="nonfinite_decoder")
        active = [i for i,s in enumerate(before) if s>self.decoders[i].cutoff]
        report = dict(triggered=None,executed=False,before=before,after=before,realized_rms=0.)
        if len(active)!=1:
            return memories,report
        view = active[0]
        report["triggered"] = VIEWS[view]
        readout = self.decoders[view]
        request = (readout.cutoff/before[view]-1)*differences[view]
        update = readout.slopes @ torch.linalg.solve(readout.regularized_gram,request)
        relative = float(update.square().mean(-1).sqrt().max())
        if not np.isfinite(relative) or relative==0:
            return memories,report
        update = update*min(1.,RMS_LIMIT/relative)
        value = current(memory,view).float()
        center = value.mean(-1,keepdim=True)
        spread = (value.var(-1,unbiased=False,keepdim=True)+1e-5).sqrt()
        normalized = F.layer_norm(value,(CHANNELS,))
        shift = torch.repeat_interleave(torch.repeat_interleave(update.reshape(4,4,CHANNELS),
                                        torch.tensor(TILES,device=memory.device),dim=0,output_size=14),
                                        torch.tensor(TILES,device=memory.device),dim=1,output_size=14)
        changed_view = (F.layer_norm(normalized+shift,(CHANNELS,))*spread+center).to(memory.dtype)
        realized = float(((changed_view.float()-value)/spread).square().mean(-1).sqrt().max())
        if not np.isfinite(realized) or realized>REALIZED_RMS_LIMIT or torch.equal(changed_view,current(memory,view)):
            return memories,report
        replaced = memory.clone()
        current(replaced,view).copy_(changed_view)
        after = [float(r.square().mean().sqrt()) for r in self.discrepancies(replaced,measurement)]
        if not np.isfinite(after).all() or not after[view]<before[view] or after[1-view]!=before[1-view]:
            return memories,report
        report.update(executed=True,after=after,realized_rms=realized)
        return [replaced,*memories[1:]],report


class Readout:
    def __init__(self,runtime,projection):
        self.original = runtime.memories
        self.projection = projection
        self.last = None

    def __call__(self,features,observation):
        native = self.original(features,observation)
        corrected,self.last = self.projection(native,observation.proprio)
        return corrected


def load(path,device):
    def tensor(v):
        return torch.as_tensor(v,device=device,dtype=torch.float32)
    with np.load(path,allow_pickle=False) as values:
        fit = {view:tuple(tensor(values[f"{view}_{key}"]) for key in ("center","spread","bias","coef","scale","cutoff"))
               for view in VIEWS}
    random = torch.randn((CHANNELS,DIM),generator=torch.Generator().manual_seed(21702)).to(device)/DIM**.5
    return Projection(random,fit)
