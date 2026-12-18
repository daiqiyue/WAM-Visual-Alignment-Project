"""Verify completed component artifacts; retain the enclosing Slurm TIMEOUT."""
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

import torch

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    torch.set_num_threads(1)
    plan = read(BASE / 'evidence/continuation5000_plan.json')
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected
    models = {m['mode']: m for m in plan['resume_models']}
    records = []
    sampling = []
    for mode in plan['modes']:
        out = BASE / 'outputs' / plan['smoke_label'] / mode / 'seed0'
        status = read(out / 'status.json')
        check = read(out / 'validation_instrumentation_test.json')
        contract = read(out / 'continuation_contract.json')
        assert contract['plan_sha256'] == plan['identity_sha256']
        assert status['status'] == 'completed' and status['updates_completed'] == 2016
        assert status['resume_test']['passed'] and status['resume_test']['parameter_max_abs_difference'] == 0
        assert status['inference_test']['exact_repeat']
        assert all(check[k] for k in ['passed', 'repeated_fixed_metrics_exact', 'RNG_restored', 'module_modes_restored'])
        for name, expected in plan['sources'].items():
            assert sha(out / 'source_snapshot_continuation' / name) == expected
        source = Path(models[mode]['checkpoint'])
        assert sha(source) == models[mode]['sha256']
        before = torch.load(source, map_location='cpu', weights_only=False)
        latest = (out / 'latest.pt').resolve()
        locked = out / 'step_02016_locked.pt'
        assert latest.stat().st_ino == locked.stat().st_ino
        assert not list(latest.parent.glob('*.partial'))
        after = torch.load(locked, map_location='cpu', weights_only=False)
        assert before['step'] == 2000 and after['step'] == 2016
        assert before['initialization'] == after['initialization'] == read(out / 'initialization.json')
        assert before['sources'] == after['sources']
        assert before['parameters'].keys() == after['parameters'].keys()
        changed = 0
        for name, value in after['parameters'].items():
            old = before['parameters'][name]
            assert value.shape == old.shape and value.dtype == old.dtype and torch.isfinite(value).all()
            changed += not torch.equal(value, old)
        assert changed > 0
        for state in after['optimizer']['state'].values():
            for value in state.values():
                if isinstance(value, torch.Tensor):
                    assert torch.isfinite(value).all()
        assert set(after['rng']) == {'python', 'numpy', 'torch', 'cuda'}
        assert len(after['rng']['cuda']) == 1
        rows = [json.loads(line) for line in (out / 'updates.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rows] == list(range(2001, 2017))
        assert all(r['alignment_weight'] == (0 if mode == 'augmentation_only' else .1) for r in rows)
        checks = rows[0]['diagnostics']
        assert checks['future_initial_noise_exact'] and checks['target_detached']
        assert checks['mapping']['GT_future_in_condition'] is False
        expected_windows = set(before['coverage']['windows']) | {r['sample'] for r in rows}
        assert set(after['coverage']['windows']) == expected_windows
        assert set(after['coverage']['episodes']) >= set(before['coverage']['episodes'])
        sampling.append([r['sample'] for r in rows])
        records.append(dict(mode=mode, actual_new_updates=16, payload_step=2016,
                            all_saved_tensors_finite=True, changed_trainable_tensors=changed,
                            unchanged_initialization_and_core_sources=True,
                            source_snapshot_files_verified=len(plan['sources']),
                            checkpoint_sha256=sha(locked), complete_checkpoint_no_partial=True,
                            exact_next_update_test_reported_by_frozen_GPU_core=True,
                            validation_instrumentation_passed=True,
                            status_record_mtime_UTC=datetime.fromtimestamp((out / 'status.json').stat().st_mtime, timezone.utc).isoformat()))
        del before, after
    assert sampling[0] == sampling[1]
    result = dict(status='passed_CPU_artifact_verification', enclosing_job='6859398',
                  enclosing_Slurm_state='TIMEOUT', enclosing_job_claimed_completed=False,
                  allocated_GPU_seconds=604, component_updates_complete=32,
                  plan_sha256=plan['identity_sha256'], records=records,
                  paired_sample_order_exact=True, new_GPU_computation=False, new_rollouts=0,
                  interpretation='Completed GPU component assertions and intact artifacts verified; scheduler TIMEOUT is retained, not relabelled. Original5000 cost gate remains unadmitted.')
    (BASE / 'evidence/continuation_smoke_CPU_verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(status=result['status'], component_updates_complete=32, Slurm_state='TIMEOUT')))


if __name__ == '__main__':
    main()
