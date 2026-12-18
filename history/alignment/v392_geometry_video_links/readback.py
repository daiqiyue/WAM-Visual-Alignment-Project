"""Audit the physical resets, sampler seeds and actions for geometric video-link trials."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from v390_directional_camera_attention import readback


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    with patch.multiple(readback, BASE=Path(__file__).resolve().parent, ARM='calibrated_video_links'):
        readback.run(args.output)
