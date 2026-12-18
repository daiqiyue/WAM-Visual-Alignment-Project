"""Resume the unchanged evaluator, excluding the observed reset-mismatch node.

No renderer tolerance, model, case, seed, or scientific source is changed.
The original controller still requires its four exact resets and IPC gate.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

from .. import development as original

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parent.parent
EXCLUDED = (
    'compute-node',
    'compute-node',
    'compute-node',
    'compute-node',
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def submission_arguments(args):
    assert len(args) == 4
    assert args[0] == '--time-min=00:35:00'
    assert args[1] == '--nodelist=unused_historical_pin'
    assert args[2] == str(BASE / 'DEVELOPMENT_GPU.sbatch')
    assert args[3] in ('2', '3', '4', '5', '6')
    return [*args[:-2], '--exclude=' + ','.join(EXCLUDED), *args[-2:]]


def fixture():
    rows = []
    for key in ('2', '3', '4', '5', '6'):
        before = ['--time-min=00:35:00', '--nodelist=unused_historical_pin',
                  str(BASE / 'DEVELOPMENT_GPU.sbatch'), key]
        after = submission_arguments(before)
        assert after[:2] == before[:2] and after[-2:] == before[-2:]
        assert len(after) == len(before) + 1
        rows.append(dict(shard=key, before=before, after=after))
    for key in ('0', '1', '7'):
        try:
            submission_arguments(['--time-min=00:35:00',
                                  '--nodelist=unused_historical_pin',
                                  str(BASE / 'DEVELOPMENT_GPU.sbatch'), key])
        except AssertionError:
            continue
        raise AssertionError('completed or invalid shard admitted')
    result = dict(actual_Slurm_calls=0, actual_GPU_calls=0,
                  completed_shards_0_and_1_rejected=True,
                  unchanged_arguments_except_node_exclusion=True, rows=rows)
    (HERE / 'local_scope_fixture.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixture', action='store_true')
    args = parser.parse_args()
    if args.fixture:
        print(json.dumps(fixture(), indent=2))
        return
    assert os.environ['SLURM_JOB_ID'].isdecimal()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    plan = json.loads((BASE / 'segmented_plan.json').read_text())
    assert all(sha(ROOT / path) == value for path, value in plan['sources'].items())
    archived = json.loads((HERE / 'archive.json').read_text())
    for index in (0, 1):
        name = f'development/verified_shard{index}.json'
        assert sha(BASE / name) == archived['files_sha256'][name]
    failure = json.loads((BASE / 'development/shard2/GPU_7282034/status.json').read_text())
    assert failure['status'] == 'infrastructure_error' and failure['results'] == []
    ledger = json.loads((BASE / 'development/dispatch.json').read_text())
    assert ledger['jobs']['0'] == '7281258' and ledger['jobs']['1'] == '7281640'
    assert ledger['jobs']['2'] != '7282034'
    admission = dict(cpu_job=os.environ['SLURM_JOB_ID'],
                     wrapper_source_sha256=sha(Path(__file__)),
                     original_development_source_sha256=sha(Path(original.__file__)),
                     scientific_source_hashes_verified=len(plan['sources']),
                     exclude_nodes=list(EXCLUDED),
                     renderer_tolerances_changed=False,
                     completed_valid_results_reused=40,
                     failed_original_GPU='7282034',
                     failed_original_scored_rollouts=0)
    (HERE / 'controller_admission.json').write_text(json.dumps(admission, indent=2) + '\n')
    submit = original.submit

    def exclude_failed_reset_node(arguments):
        return submit(submission_arguments(arguments))

    original.submit = exclude_failed_reset_node
    original.execute(None)


if __name__ == '__main__':
    main()
