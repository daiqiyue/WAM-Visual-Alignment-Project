"""Independently verify the contiguous completed fixed Plus prefix of a grasp study."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess


ALIGNMENT = Path(__file__).resolve().parents[1]
HEATMAP = ALIGNMENT / 'v143_spatial_grasp_policy' / 'development'
RESIDUAL = ALIGNMENT / 'v145_grasp_residual' / 'development'
KEYS = ('case_id', 'task_index', 'suite', 'category', 'perturbation', 'init_state_id', 'policy_seed', 'protocol_sha256')
METADATA_KEYS = ('case_id', 'task_index', 'suite', 'category', 'init_state_id', 'protocol_sha256')


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def proof(path):
    record = load(path)
    job = record['job']
    states = subprocess.check_output(['sacct','-X','-n','-P','-j',job,'-o','JobID,State,ExitCode'], text=True).strip()
    assert states == f'{job}|COMPLETED|0:0' and len(record['rows']) == 20, (path, states)
    return record['rows']


def start(row):
    path = Path(row['metadata'])
    assert digest(path) == row['metadata_sha256']
    metadata = load(path)
    assert metadata['reset_and_all_chunk_seeds_verified'] and metadata['steps'] == row['steps']
    assert bool(metadata['success']) == bool(row['success']) and all(metadata[k] == row[k] for k in METADATA_KEYS)
    if row['suite'] == 'plus':
        assert metadata['name'] == row['perturbation'] and metadata['policy_seed'] == row['policy_seed']
    else:
        with (path.parent / 'action_trace.jsonl').open() as source:
            assert json.loads(next(source))['action_seed'] == row['policy_seed'] + 1
    guard = load(path.parent / 'canonical_start_guard.json')
    assert guard['passed']
    return guard['actual']


def summarize(candidate_dir):
    control_dir = HEATMAP / 'detached'
    metrics = defaultdict(lambda: dict(cases=0, reference=0, candidate=0, paired=dict(same=0,gain=0,loss=0), changed=[]))
    rows, sources, checkpoint_sha = [], {}, [set(), set()]
    paired_shards = []
    for shard in range(7):
        paths = [directory / f'verified_shard{shard}.json' for directory in (control_dir,candidate_dir)]
        if not all(path.exists() for path in paths):
            break
        for path in paths:
            sources[str(path)] = digest(path)
        for left, right in zip(*(proof(p) for p in paths), strict=True):
            assert all(left[k] == right[k] for k in KEYS) and start(left) == start(right)
            for target, row in zip(checkpoint_sha,(left,right),strict=True):
                target.add(row['checkpoint_sha256'])
            ref, cand = bool(left['success']), bool(right['success'])
            direction = 'same' if ref == cand else 'gain' if cand else 'loss'
            case = {k:left[k] for k in KEYS}
            for group in ('Clean',) if left['suite']=='clean' else ('Plus',left['category']):
                record = metrics[group]
                record['cases'] += 1
                record['reference'] += ref
                record['candidate'] += cand
                record['paired'][direction] += 1
                if direction != 'same':
                    record['changed'].append(dict(case_id=left['case_id'],direction=direction))
            rows.append(dict(case, reference=ref,candidate=cand,shard=shard,canonical_start_verified=True))
        paired_shards.append(shard)
    assert len(rows) == len({r['case_id'] for r in rows}) == len(paired_shards)*20
    assert rows and all(len(s)==1 for s in checkpoint_sha)
    return dict(utc=datetime.now(timezone.utc).isoformat(),paired_shards=paired_shards,metrics=metrics,
                scope='clean followed by contiguous fixed and exposed LIBERO-Plus development cases',
                rows=rows,source_sha256=sources,reference_checkpoint=next(iter(checkpoint_sha[0])),
                candidate_checkpoint=next(iter(checkpoint_sha[1])))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('experiment',choices=('heatmap','residual'))
    cli.add_argument('--out',type=Path)
    args = cli.parse_args()
    directory = HEATMAP / 'aligned' if args.experiment == 'heatmap' else RESIDUAL
    result = summarize(directory)
    if args.out:
        with args.out.open('x') as handle:
            json.dump(result,handle,indent=2)
            handle.write('\n')
    print(json.dumps(result['metrics'],indent=2))


if __name__=='__main__':
    main()
