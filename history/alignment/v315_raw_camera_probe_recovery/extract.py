"""Allow the raw 128-pixel clean cameras in the existing DINOv2 readout."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import sha
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import recover_and_compare as encoder
from v311_fixture_stage_visual_readout import readout


BASE=Path(__file__).resolve().parent


def teacher_grid(model,current,projection):
    """Same DINO resize, normalization and grid math for raw square RGB."""
    import torch
    from torch.nn import functional as F

    rgb=np.stack((current.image,current.wrist_image))
    assert rgb.dtype==np.uint8 and rgb.ndim==4 and rgb.shape[0]==2 and rgb.shape[-1]==3
    assert rgb.shape[1]==rgb.shape[2] and rgb.shape[1] in (128,256)
    rgb=torch.from_numpy(rgb).permute(0,3,1,2).to(projection.device,dtype=torch.float32)/255
    rgb=F.interpolate(rgb,(448,448),mode="bilinear",align_corners=False)
    rgb=(rgb-rgb.new_tensor([.485,.456,.406])[None,:,None,None])/rgb.new_tensor([.229,.224,.225])[None,:,None,None]
    hidden=model(pixel_values=rgb).last_hidden_state[:,1+model.config.num_register_tokens:]
    assert hidden.shape==(2,1024,768)
    pooled=F.interpolate(hidden.transpose(1,2).reshape(2,768,32,32),(14,14),mode="area")
    reduced=F.layer_norm(pooled.flatten(2).transpose(1,2),(768,))@projection
    return F.normalize(reduced-reduced.mean(dim=1,keepdim=True),dim=-1)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("task",type=int,choices=(2,8))
    cli.add_argument("parent")
    a=cli.parse_args()
    assert all(sha(p)==h for p,h in read(BASE/"sources.json").items())
    with patch.object(encoder,"teacher_grid",teacher_grid):
        readout.extract(a.task,a.parent)
