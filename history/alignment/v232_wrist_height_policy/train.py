"""Use the existing native continuation with world-vertical supervision."""

from unittest.mock import patch

from v33.common import write
from v229_wrist_depth_policy import train as native
from v231_gravity_height_alignment.qualify import height_loss

from .prepare import OUT, checked


ORDINARY_STEP = native.step


def step(*args,**kwargs):
    row = ORDINARY_STEP(*args,**kwargs)
    row["height_loss_metres"] = row.pop("depth")
    row["weighted_height_gradient"] = row.pop("weighted_depth_gradient")
    return row


def write_record(path,value):
    if "wrist_depth" in value:
        value = dict(value)
        value["wrist_height"] = value.pop("wrist_depth")
        value["wrist_height_mae_metres"] = value.pop("wrist_log_depth_abs_error")
    write(path,value)


def run():
    with patch.multiple(native,OUT=OUT,checked=checked,auxiliary=height_loss,step=step,write=write_record):
        native.run()


if __name__ == "__main__":
    run()
