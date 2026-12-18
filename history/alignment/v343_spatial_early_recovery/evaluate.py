"""Retry only the zero-action early scoring failure with valid arm names."""

import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

from v341_spatial_capped_early_development import evaluate as original


BASE = Path(__file__).resolve().parent
OUT = BASE / "development"
ARMS = ("capped_early", "native_early")
PREVIOUS = ("capped_750", "native_750")
ORIGINAL_ROOT = Path(original.__file__).resolve().parent


def run(arguments):
    assert all(re.fullmatch(r"[a-z_]+", arm) for arm in ARMS)
    with patch.multiple(original, BASE=BASE, OUT=OUT, REGISTRY=OUT / "registry.json", ARMS=ARMS):
        if arguments == ["dispatch"]:
            OUT.mkdir(exist_ok=True)
            if not original.REGISTRY.exists():
                assert original.freeze()
            for before, after in zip(PREVIOUS, ARMS, strict=True):
                old = json.loads((ORIGINAL_ROOT / "development" / before / "plan.json").read_text())
                new = json.loads((OUT / after / "plan.json").read_text())
                fixed = ("point", "train_plan", "cases", "protocol", "clean_fixture",
                         "replan_steps", "renderer", "original_clean_fit_only", "plus_not_used_for_fit")
                assert all(new[key] == old[key] for key in fixed)
            original.dispatch()
        else:
            command, arm, shard = arguments
            assert command == "score" and arm in ARMS and int(shard) in range(7)
            original.score(arm, int(shard))


if __name__ == "__main__":
    run(sys.argv[1:])
