"""CPU checks on the real case mapping and existing reference metadata only."""
import csv
import datetime
import json
import os
from pathlib import Path
from .common import ROOT, HERE, gate, sha, read


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    training, evaluation, plan = gate()
    mapping = read(HERE / 'case_mapping.json')['cases']
    with (ROOT / 'alignment/v16/evaluation/by_case.csv').open() as f:
        old = list(csv.DictReader(f))
    assert len(old) == 80
    for case in mapping:
        rows = [r for r in old if r['case_id'] == case['case_id']]
        assert len(rows) == 2 and {r['model'] for r in rows} == {'native_official_aug', 'native_official_memory'}
        for row in rows:
            assert int(row['task_index']) == case['task_index'] and row['category'] == case['category']
            assert row['base_task_name'] == case['base_task_name']
            assert row['Plus_id'] == (str(case['Plus_id']) if case['Plus_id'] is not None else '')
            meta = read(row['metadata'])
            reset = read(Path(row['metadata']).parent / 'reset.json')
            assert reset['RNG_seed'] == case['policy_seed'] == 7 and meta['case_id'] == case['case_id']
    path = HERE / 'CPU_preflight.json'; assert not path.exists()
    result = dict(passed=True, CPU_job=os.environ['SLURM_JOB_ID'], checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  plan_sha256=plan['identity_sha256'], mapping_cases=40, real_reference_rows_checked=80,
                  mapping_sha256=sha(HERE / 'case_mapping.csv'), new_outcomes_read=0, old_successes_used_for_selection=False,
                  new_GPU_jobs=0, new_rollouts=0, formal_or_reserved=False)
    path.write_text(json.dumps(result, indent=2) + '\n'); print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
