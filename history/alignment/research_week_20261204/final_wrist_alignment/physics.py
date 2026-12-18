"""Replay the new actions with the existing clean-defined physical grasp criterion."""
import sys
from pathlib import Path
from unittest.mock import patch
from research_week_20261204.visual_flow_correction import physics as registered
from .review import HERE

if __name__=='__main__':
    with patch.object(registered,'HERE',HERE):
        registered.main(sys.argv[1],Path(sys.argv[2]))
