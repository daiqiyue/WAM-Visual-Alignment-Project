"""Read actual generator seeds in addition to the canonical trial and command receipts."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from v33.common import sha, write
from v390_directional_camera_attention import readback


BASE = Path(__file__).resolve().parent


def run(arm, output):
    root = BASE / arm
    committed = root / 'development' / arm
    reference = BASE / 'v184_query_free_wrist_policy'
    assert reference.resolve() == BASE.parent / 'v184_query_free_wrist_policy'
    with TemporaryDirectory(dir='/tmp', prefix='researcher_progressive_video_audit_') as tmp:
        snapshot = Path(tmp) / 'results.json'
        with patch.multiple(readback, BASE=root, ARM=arm):
            readback.run(snapshot)
        d = readback.read(snapshot)
    base_trace = readback.read(committed / 'plan.json')['recipe']
    assert base_trace['video_seed_rule'] == 'same native base seed plus actual chunk index verified at prepare_current'
    total = 0
    for row in d['rows']:
        suite = 'clean' if row['category'] == 'Clean' else 'plus'
        folder = committed / 'private_rollouts/rollouts' / suite / row['case']
        traces = [folder / name for name in ('actual_video_noise_seed.jsonl', 'action_trace.jsonl')]
        video, execution = ([json.loads(line) for line in p.read_text().splitlines()] for p in traces)
        assert len(video) == len(execution) > 0
        for i, (v, e) in enumerate(zip(video, execution, strict=True)):
            assert v['chunk'] == e['chunk'] == i
            assert v['actual_video_seed'] == e['video_seed'] == 7 + i
            assert e['action_seed'] == v['actual_video_seed'] + 1
        total += len(video)
        row.update(actual_video_seed_count=len(video), actual_video_seed_trace_sha256=sha(traces[0]))
    d.update(actual_video_seeds_verified=total, candidate=arm, smoke_qualification=base_trace['qualification'])
    assert not output.exists()
    write(output, d)
    print('ACTUAL_PROGRESSIVE_VIDEO_SEEDS', d['actual_completed'], total, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('arm')
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    run(args.arm, args.output)
