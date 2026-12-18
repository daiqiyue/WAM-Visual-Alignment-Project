"""Join each original stage probe task to its successful Slurm allocation."""
from argparse import ArgumentParser
from unittest.mock import patch

from v309_clean_fixture_label_pool import labels
from v311_fixture_stage_visual_readout import readout


def run(original,recovered):
    a,b=(labels.slurm(key) for key in (original,recovered))
    assert set(a)=={2} and set(b)=={8}
    with patch.object(labels,"slurm",return_value=a|b):
        readout.audit("merged verified H100 tasks")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("original")
    p.add_argument("recovered")
    a=p.parse_args()
    run(a.original,a.recovered)
