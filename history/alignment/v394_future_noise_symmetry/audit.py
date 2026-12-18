"""Independently verify actual case results and progressive noise receipts."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from v33.common import sha, write
from v390_directional_camera_attention import readback

from .symmetry import ARMS, PARTNER_OFFSET


BASE = Path(__file__).resolve().parent


def audit(arm, output):
    with TemporaryDirectory(dir='/tmp', prefix='researcher_future_pair_audit_') as directory:
        temporary = Path(directory) / 'cases.json'
        with patch.multiple(readback, BASE=BASE, ARM=arm):
            readback.run(temporary)
        report = readback.read(temporary)
    branch = BASE / 'development' / arm
    recipe = readback.read(branch / 'plan.json')['recipe']
    assert recipe['video_seed_rule'] == 'same native base seed plus actual chunk index verified at prepare_current'
    assert recipe['partner_seed_offset'] == (None if arm == ARMS[0] else PARTNER_OFFSET)
    total = 0
    for row in report['rows']:
        suite = 'clean' if row['category'] == 'Clean' else 'plus'
        case = branch / 'private_rollouts/rollouts' / suite / row['case']
        trace = case / 'actual_video_noise_seed.jsonl'
        actual, scored = [
            [json.loads(line) for line in path.read_text().splitlines()]
            for path in (trace, case / 'action_trace.jsonl')
        ]
        assert len(actual) == len(scored) > 0
        for i, (video, action) in enumerate(zip(actual, scored, strict=True)):
            assert video['chunk'] == action['chunk'] == i
            assert video['actual_video_seed'] == action['video_seed'] == 7 + i
            assert action['action_seed'] == 8 + i
        total += len(actual)
        row.update(actual_video_seed_count=len(actual), actual_video_seed_trace_sha256=sha(trace))
    assert not output.exists()
    report.update(arm=arm, actual_video_seeds_verified=total, qualification=recipe['qualification'])
    write(output, report)
    print('FUTURE_PAIR_VERIFIED', arm, report['actual_completed'], total, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('arm', choices=ARMS)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    audit(args.arm, args.output)
