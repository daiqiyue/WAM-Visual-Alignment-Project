"""Accept the frozen comparison only after Slurm and all prelocked rows agree."""

import hashlib
import json
from pathlib import Path
import random
from statistics import mean, quantiles
import subprocess
import sys


BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(rows, methods):
    by_task = {task: [r for r in rows if r['task'] == task] for task in sorted({r['task'] for r in rows})}
    scores = {}
    for method in methods:
        task_means = {}
        wins = ties = 0
        margins = []
        for task, group in by_task.items():
            values = [r['representations'][method] for r in group]
            differences = [r['positive'] - r['negative'] for r in values]
            assert all(-1.00001 <= r[k] <= 1.00001 for r in values for k in ('positive', 'negative'))
            n = sum(x > 0 for x in differences)
            task_means[task] = n / len(group)
            margins.extend(differences)
            wins += n
            ties += sum(x == 0 for x in differences)
        scores[method] = dict(correct=wins, total=len(rows), ties=ties, task_macro=mean(task_means.values()),
                              task_rates=task_means, mean_cosine_margin=mean(margins))
    relation, original = (scores[m]['task_rates'] for m in ('current_relation', 'temporal_delta'))
    differences = [relation[task] - original[task] for task in by_task]
    rng = random.Random(148)
    draws = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(10000))
    interval = quantiles(draws, n=40, method='inclusive')
    return dict(scores=scores, task_counts={task: len(group) for task, group in by_task.items()},
                relation_minus_temporal=mean(differences), descriptive_task_bootstrap95=[interval[0], interval[-1]])


def verify(job):
    end = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', job, '-o', 'JobID,State,ExitCode,ElapsedRaw'], text=True)
    record, = [line.split('|') for line in end.splitlines() if line.startswith(job + '|')]
    assert record[:3] == [job, 'COMPLETED', '0:0']
    p = read(BASE / 'plan.json')
    stable = json.dumps({k: v for k, v in p.items() if k != 'identity_sha256'}, sort_keys=True, separators=(',', ':'))
    assert p['identity_sha256'] == hashlib.sha256(stable.encode()).hexdigest()
    assert all(sha(ROOT / f) == expected for f, expected in p['sources'].items())
    root = BASE / f'GPU_{job}'
    done = read(root / 'completed.json')
    assert done['job'] == job and done['plan'] == p['identity_sha256'] and done['checkpoint'] == p['checkpoints']['native_5000']
    assert done['unchanged'] and done['same_native_action_H17'] and done['optimizer_updates'] == done['Plus_reads'] == done['new_rollouts'] == 0
    assert done['actual_start_and_end_model_fingerprint'] != hashlib.sha256().hexdigest()
    report = {}
    for split, expected in p['pairs'].items():
        f = root / f'{split}.json'
        assert sha(f) == done['source_sha256'][split]
        rows = read(f)
        assert len(rows) == len(expected) == done['measured'][split]
        for row, pair in zip(rows, expected, strict=True):
            assert row['index'] == pair['index'] and row['task'] == pair['anchor']['task_index']
            for role in ('anchor', 'positive', 'negative'):
                window = pair[role]
                assert row[role] == f"episode{window['episode_index']}:frame{window['frame']}"
            assert row['seed'] == 1480000 + pair['index'] and row['exact_triplet_noise']
            assert row['rgb_condition'] == [0] and row['views'] == ['external', 'wrist']
            assert set(row['representations']) == set(p['representations'])
        report[split] = summarize(rows, p['representations'])
    assert len(report['validation']['task_counts']) == 10
    with (BASE / 'verified.json').open('x') as f:
        json.dump(dict(status='completed_frozen_action_matching', gpu_job=job, allocated_seconds=int(record[3]),
                       plan=p['identity_sha256'], result=report, source_sha256=done['source_sha256']), f, indent=2)
        f.write('\n')
    print(json.dumps(report['validation'], indent=2))


if __name__ == '__main__':
    verify(sys.argv[1])
