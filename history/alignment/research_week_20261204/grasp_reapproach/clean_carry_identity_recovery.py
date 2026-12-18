"""Recover a single clean feature task with bounded, throttled range reads."""

from argparse import ArgumentParser
from pathlib import Path
from time import sleep
from unittest.mock import patch

from ..background_carry_correction import early_visual
from ..camera_geometry_gate.qualify import sha, write
from . import clean_carry_identity


BLOCK_BYTES = 2 * 1024**2
TRANSPORT_BYTE_LIMIT = 1536 * 1024**2
DELAYS_SECONDS = (60, 120, 240)


class QuietRange(early_visual.RetryRangeFile):
    def __init__(self, url, byte_limit):
        # A 2 MiB read can sweep unused bytes between sparse RGB frames.
        super().__init__(url, byte_limit=max(byte_limit, TRANSPORT_BYTE_LIMIT))

    def block(self, index):
        self.block_size = BLOCK_BYTES
        for delay in (*DELAYS_SECONDS, None):
            try:
                return super().block(index)
            except OSError as error:
                if delay is None or "received 429" not in str(error):
                    raise
                print(f"Public clean source returned 429. Waiting {delay} seconds.", flush=True)
                sleep(delay)


def run(task):
    with patch.object(early_visual, "RetryRangeFile", QuietRange):
        clean_carry_identity.features(task)
    result, = clean_carry_identity.OUT.glob(f"GPU_*_t{task}/verified.json")
    write(result.with_name("read_transport.json"), dict(
        source=sha(Path(__file__)), produced_receipt=sha(result), task=task,
        byte_range=BLOCK_BYTES, byte_ceiling=TRANSPORT_BYTE_LIMIT,
        throttle_waits=list(DELAYS_SECONDS), plus_training_inputs=0))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("task", type=int)
    args = parser.parse_args()
    run(args.task)
