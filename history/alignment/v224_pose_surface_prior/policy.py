"""Select conservative wrist-workspace interiors using only observed pose and instruction."""

from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from v33.common import sha

from .fit import BASE, SPLIT, features, neighbors, read


WRIST = "wrist_image"
CELL_CAP = 32


class WorkspacePrior:
    def __init__(self,result):
        artifact=Path(result["pose_bank"])
        assert result["original_clean_only"] and sha(artifact)==result["pose_bank_sha256"]
        self.limits=result["resolved_limits"]
        self.bank={}
        episodes=read(SPLIT)["episodes"]
        self.instructions={r["instruction"]:r["task_index"] for r in episodes}
        assert set(self.instructions.values())==set(range(10))
        with np.load(artifact,allow_pickle=False) as arrays:
            for task in range(10):
                use=(arrays["views"]==WRIST)&(arrays["tasks"]==task)
                self.bank[task]=(features(arrays["poses"][use]),arrays["episodes"][use],arrays["cells"][use])

    def cells(self,proprio,instruction):
        task=self.instructions.get(instruction)
        if task is None:
            return np.empty(0,dtype=np.int64)
        current=np.asarray(proprio,dtype=np.float32)
        assert current.shape==(8,) and np.isfinite(current).all()
        position,rotation=features(current[None,:6])
        features_bank,episodes,cells=self.bank[task]
        chosen,radius=neighbors((position[0],rotation[0]),features_bank,episodes)
        if radius>self.limits[f"{task}:{WRIST}"]:
            return np.empty(0,dtype=np.int64)
        proposed=cells[chosen].all(axis=0).reshape(14,14)
        distance=distance_transform_edt(np.pad(proposed,1))[1:-1,1:-1].reshape(-1)
        eligible=np.flatnonzero(distance>np.sqrt(2))
        ranking=np.lexsort((eligible,-distance[eligible]))
        return eligible[ranking[:CELL_CAP]]

    def current_mask(self,current,device):
        import torch

        cells=self.cells(current.proprio,current.instruction)
        if len(cells)<2:
            return None
        selected=torch.zeros(784,dtype=torch.bool,device=device)
        selected[(cells//14)*28+14+(cells%14)]=True
        return selected


def prior_from_receipt(out=BASE):
    receipt=read(out/"submission.json")
    evidence=Path(out)/f"CPU_{receipt['job']}"/"completed.json"
    return WorkspacePrior(read(evidence)),evidence
