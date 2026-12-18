"""Summarize execution progress without opening evaluation success labels."""
import json
from pathlib import Path
from .common import BASE, now, write


def main():
    report = dict(utc=now(), status='running', training={}, evaluation={})
    for method, attempt in [('relation', 0), ('cross_view', 1), ('temporal_stage', 0)]:
        directory = BASE / 'outputs' / f'{method}_full_attempt{attempt}' / 'warm_theia/seed0'
        status = directory / 'status.json'
        record = dict(status='planned', updates_completed=0)
        if status.exists():
            raw = json.loads(status.read_text())
            record = {key: raw.get(key) for key in ['status', 'updates_completed', 'job_id', 'elapsed_seconds', 'error']}
        report['training'][method] = record
    for arm in ['baseline', 'patch', 'relation', 'cross_view', 'temporal_stage']:
        shards = []
        for shard in range(7):
            path = BASE / 'evaluation' / arm / f'shard{shard}/status.json'
            row = dict(shard=shard, status='planned', completed_trials=0)
            if path.exists():
                raw = json.loads(path.read_text())
                row.update({key: raw.get(key) for key in ['status', 'completed_trials', 'job_id', 'error']})
            shards.append(row)
        report['evaluation'][arm] = shards
    report['valid_new_rollouts'] = sum(row['completed_trials'] or 0 for shards in report['evaluation'].values() for row in shards)
    if all(row['status'] == 'completed' for row in report['training'].values()) and report['valid_new_rollouts'] == 700:
        report['status'] = 'computation_completed_analysis_pending'
        completion = BASE / 'completion.json'
        if completion.exists() and json.loads(completion.read_text())['status'] == 'completed':
            report['status'] = 'completed'
            report['report'] = str(BASE / 'REPORT.md')
            report['final_verification'] = str(completion)
    write(BASE / 'STATUS.json', report)
    print(json.dumps(dict(utc=report['utc'], training=report['training'],
        evaluation={arm: dict(completed=sum(row['completed_trials'] or 0 for row in shards),
                    shards=[(row['shard'], row['status'], row['completed_trials']) for row in shards])
                    for arm, shards in report['evaluation'].items()},
        valid_new_rollouts=report['valid_new_rollouts']), indent=2))


if __name__ == '__main__':
    main()
