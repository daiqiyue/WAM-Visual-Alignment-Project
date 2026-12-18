"""Preserve the checkpoint fingerprint's parameter membership during frozen inference."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from v33.common import sha
from v227_clean_metric_geometry.depth import read
from v246_pregrasp_target_localization import recover_and_compare as encoder
from v311_fixture_stage_visual_readout import readout
from v315_raw_camera_probe_recovery.extract import teacher_grid
from v67_arps import utils

BASE=Path(__file__).resolve().parent


class FrozenCheckpointFingerprint:
    def __init__(self):
        self.parameters=None
        self.calls=0

    def __call__(self,model):
        import torch

        current=dict(model.named_parameters())
        if self.parameters is None:
            self.parameters=tuple(name for name,p in current.items() if p.requires_grad)
            assert self.parameters
        else:
            assert not any(p.requires_grad for p in current.values())
        value=sha256()
        for name in self.parameters:
            value.update(name.encode())
            value.update(current[name].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        self.calls+=1
        return value.hexdigest()


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("task",type=int,choices=(2,8))
    cli.add_argument("parent")
    a=cli.parse_args()
    assert all(sha(p)==h for p,h in read(BASE/"sources.json").items())
    fingerprint=FrozenCheckpointFingerprint()
    with patch.object(encoder,"teacher_grid",teacher_grid),patch.object(utils,"fingerprint",fingerprint):
        readout.extract(a.task,a.parent)
    assert fingerprint.calls==2 and len(fingerprint.parameters)==336
