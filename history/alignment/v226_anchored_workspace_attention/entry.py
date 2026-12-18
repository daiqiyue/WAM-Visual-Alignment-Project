"""Use the same clean and direct protocols for numerically anchored attenuation."""

import sys
from pathlib import Path
from unittest.mock import patch

from v33.common import SHARED

from .bias import anchored_attention


BASE=Path(__file__).resolve().parent
OUT=BASE/"development"
ASSETS=SHARED/"assets/cosmos_visual_alignment/v226_anchored_workspace_attention/evaluation"


def run():
    stage=sys.argv.pop(1)
    if stage=="validate":
        assert len(sys.argv)==1
        from v225_workspace_attention_bias import validate_gpu as previous

        with patch.multiple(previous,BASE=BASE,workspace_attention=anchored_attention):
            previous.run()
    else:
        assert stage=="development"
        from v225_workspace_attention_bias import development as previous

        with patch.multiple(previous,BASE=BASE,OUT=OUT,ASSETS=ASSETS,ARM="anchored_workspace_attention",
                            workspace_attention=anchored_attention):
            previous.run()


if __name__=="__main__": run()
