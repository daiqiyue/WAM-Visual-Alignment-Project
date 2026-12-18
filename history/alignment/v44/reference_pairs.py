"""Read-only binding of all140 cases and both completed warm controls."""
import csv
import json
from pathlib import Path
from .common import BASE, ROOT, digest, now, plan, sha, write


def main():
    identity = plan(); cases = {c['case_id']:c for c in identity['planned_evaluation']['cases']}
    source = ROOT / 'alignment/v35/all_seven_results/rollouts.csv'
    rows = list(csv.DictReader(source.open())); references = {}
    assert len(cases) == 140
    for arm in ['baseline','patch']:
        selected = [r for r in rows if r['arm'] == arm]
        assert len(selected) == 140 and {r['case_id'] for r in selected} == set(cases)
        values = {}
        for row in selected:
            case = cases[row['case_id']]; path = Path(row['metadata']); result = json.loads(path.read_text())
            assert result['status'] == 'completed' and result['v34_completed']
            assert result['checkpoint_sha256'] == identity['reference_models'][arm]['sha256']
            assert result['reset_and_all_chunk_seeds_verified'] and isinstance(result['success'],bool)
            guard = path.parent / 'canonical_start_guard.json'; physical = path.parent / 'raw_initial_state_guard.json'
            assert json.loads(guard.read_text())['passed'] and json.loads(physical.read_text())['passed']
            assert row['category'] == case['category'] and int(row['task_index']) == case['task_index']
            video = path.parent / 'simulator_rollout.mp4'; assert video.exists() and video.stat().st_size > 0
            values[row['case_id']] = dict(metadata=str(path),metadata_sha256=sha(path),guard_sha256=sha(guard),
                video=str(video),checkpoint_sha256=result['checkpoint_sha256'])
        references[arm] = values
    for case_id in cases:
        first = Path(references['baseline'][case_id]['metadata']).parent / 'canonical_start_guard.json'
        second = Path(references['patch'][case_id]['metadata']).parent / 'canonical_start_guard.json'
        assert json.loads(first.read_text())['actual'] == json.loads(second.read_text())['actual']
    value = dict(status='completed',utc=now(),plan_sha256=identity['identity_sha256'],
        source_CSV=str(source),source_CSV_sha256=sha(source),references=references,
        reference_rows=280,cases=140,new_rollouts=0,no_success_filtering=True)
    value['identity_sha256'] = digest(value); write(BASE / 'reference_pairs.json',value)


if __name__ == '__main__':main()
