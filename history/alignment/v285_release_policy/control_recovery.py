"""Resume the read-only matched release reference after job 7226644."""

from argparse import ArgumentParser
from unittest.mock import patch

from v276_expert_release_waypoint import readout
from v282_placement_policy import control_readback

from . import production, verify


def execute(stage, job=None):
    with patch.object(production, "validate", production.object_policy.validate, create=True):
        with patch.multiple(control_readback, production=production, registered=readout, verify=verify):
            if stage == "run":
                control_readback.run()
            else:
                control_readback.audit(job)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "audit"))
    parser.add_argument("job", nargs="?")
    args = parser.parse_args()
    execute(args.stage, args.job)
