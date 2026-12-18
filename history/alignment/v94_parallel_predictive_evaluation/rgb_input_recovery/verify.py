"""CPU comparison of retained zero-action arrays; never loosen RGB guards."""
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parent
ASSETS = Path('/path/to/shared/assets/cosmos_visual_alignment/v94_parallel_predictive_evaluation')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    plan = json.loads((BASE / 'plan.json').read_text())
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    reference = ASSETS / 'reset_probes/none/GPU_7166633/clean_t00_i07_0.npz'
    rows = []
    with np.load(reference, allow_pickle=False) as original:
        for arm, job in [('current', 7166680), ('current', 7166683),
                         ('future', 7166681), ('none', 7166682), ('future', 7166727)]:
            dest = ASSETS / 'reset_probes' / arm / f'GPU_{job}'
            path = dest / 'clean_t00_i07_0.npz'
            binding = json.loads((dest / 'binding/EGL_CUDA_binding.json').read_text())
            progress = json.loads((dest / 'progress.json').read_text())
            passed = all(r['passed'] for r in progress['rows'])
            assert passed == (job not in (7166680, 7166683))
            if passed:
                assert len(progress['rows']) == 4
            row = dict(arm=arm, GPU_job=job, path=str(path), sha256=sha(path),
                       binding=binding, all_four_canonical_exact=passed, fields={})
            with np.load(path, allow_pickle=False) as actual:
                for key in ['image', 'wrist_image', 'proprio', 'simulator_state']:
                    first, second = original[key], actual[key]
                    assert first.shape == second.shape and first.dtype == second.dtype
                    diff = np.abs(first.astype(np.float64) - second.astype(np.float64))
                    row['fields'][key] = dict(exact=np.array_equal(first, second),
                        mean_absolute_difference=float(diff.mean()),
                        maximum_absolute_difference=float(diff.max()),
                        changed_fraction=float((diff != 0).mean()))
                assert row['fields']['proprio']['exact'] and row['fields']['simulator_state']['exact']
                assert row['fields']['image']['exact'] == passed
                assert row['fields']['wrist_image']['exact'] == passed
            rows.append(row)
    # Failed qualifications precede both model restoration and per-case claims.
    for failed in plan['failed']:
        status = json.loads((Path(failed['archive']) / 'evaluation_status.json').read_text())
        assert status['completed_trials'] == 0 and not status['results']
        assert 'inference_contract' not in status
    budget = json.loads((BASE.parent / 'budget.json').read_text())
    assert all(v['job'] not in ('7166680', '7166683') for v in budget['active'].values())
    assert not any(v['job'] in ('7166680', '7166683') for v in budget['history'])
    result = dict(status='completed_CPU_retained_array_and_no_policy_execution_audit',
        utc=datetime.now(timezone.utc).isoformat(), plan_sha256=sha(BASE / 'plan.json'),
        source_sha256=sha(__file__), reference=str(reference), reference_sha256=sha(reference),
        rows=rows, failed_policy_actions=0, failed_policy_rollouts=0, new_training_updates=0,
        conclusion='Two RGB-only qualification failures. Other allocations exactly match canonical input; physical GPU0 on node011-28 is associated with these two failures, but causality and rendering root cause remain unproven. Recovery changes node eligibility only and preserves strict per-allocation qualification.')
    (BASE / 'CPU_verified.json').write_text(json.dumps(result, indent=2) + '\n')
    print(result['status'])


if __name__ == '__main__':
    main()
