"""Independent CPU verification and explicit correction of raw shape metadata."""
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    plan = read(HERE / 'plan.json'); submission = read(HERE / 'submission.json')
    assert submission['stdout'].strip() == '7286476'
    out = HERE / 'GPU_7286476'; raw = read(out / 'completed.json')
    assert raw['plan_sha256'] == submission['plan_sha256'] == sha(HERE / 'plan.json')
    assert all(sha(path) == expected for path, expected in plan['sources'].items())
    assert sha(out / 'source_at_execution.py') == plan['sources'][str((HERE / 'run.py').resolve())]
    assert raw['status'] == 'completed_actual_Cosmos_reference_qualification'
    assert raw['ordinary_archived_action_FM_exact'] == raw['fixed_C0_reference_exact'] == 80
    assert raw['FP32_trainable_tensors'] == 336 and raw['FP32_trainable_elements'] == 8160256
    assert all(raw[k] is True for k in ['student_parameters_and_registered_buffers_preserved',
        'registered_frozen_base_parameters_unchanged', 'restored_optimizer_state_unchanged',
        'Python_NumPy_Torch_CUDA_global_RNG_preserved', 'two_future_RGB_tripwires_passed'])
    assert all(raw[k] == 0 for k in ['optimizer_steps_performed', 'autograd_backward_calls',
                                    'scored_rollouts', 'new_Shared_assets'])
    expected = [(p['label'], i) for p in plan['points'] for i in plan['validation_indices']]
    assert [(r['point'], r['index']) for r in raw['rows']] == expected
    assert Counter(r['point'] for r in raw['rows']) == {p['label']: 20 for p in plan['points']}
    by_point = {p['label']: p for p in plan['points']}
    common = plan['points'][0]['expected_validation']; hashes = {}
    for row in raw['rows']:
        item = by_point[row['point']]['expected_validation'][str(row['index'])]
        assert row['key'] == item['key'] and row['episode'] == item['episode']
        assert row['action_fm'] == item['action_fm']
        assert row['C0_action_fm'] == common[str(row['index'])]['action_fm']
        assert row['exact_archived_action_FM'] and row['exact_fixed_C0_reference']
        hashes.setdefault(row['index'], row['reference_velocity_sha256'])
        assert hashes[row['index']] == row['reference_velocity_sha256']
    assert sum(r['future_RGB_tripwire'] is True for r in raw['rows']) == 2
    assert len({r['episode'] for r in raw['rows']}) == 10
    # The raw summary has an incorrect hardcoded7. Derive the contract from
    # the exact loaded source plus the shape assertion actually passed80 times.
    loader = ROOT / 'alignment/v3/data.py'
    assert sha(loader) == plan['sources'][str(loader)]
    tree = ast.parse(loader.read_text())
    at = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == 'at')
    padded = next(node.value for node in ast.walk(at) if isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'padded' for t in node.targets))
    assert isinstance(padded, ast.Call)
    padded_shape = [n.value for n in padded.args[0].elts]
    assert padded_shape == [8, 8]
    result_dict = next(node.value for node in ast.walk(at) if isinstance(node, ast.Return))
    actions = next(v for k, v in zip(result_dict.keys, result_dict.values()) if k.value == 'actions')
    assert isinstance(actions, ast.Name) and actions.id == 'padded'
    source = (out / 'source_at_execution.py').read_text()
    assert "assert velocity.shape == (repeats, *item['actions'].shape)" in source
    assert "assert repeats == 4" in source
    assert raw['velocity_shape'] == [4, 8, 7]
    actual = [raw['native_action_training_repeats'], *padded_shape]
    assert actual == [4, 8, 8]
    sacct = subprocess.run(['sacct', '-X', '-j', '7286422,7286476', '--noheader',
        '--parsable2', '--format=JobIDRaw,State,ElapsedRaw,ExitCode'],
        capture_output=True, text=True, check=True).stdout
    assert '7286476|COMPLETED|398|0:0' in sacct
    assert '7286422|CANCELLED' in sacct and '|203|' in sacct
    (out / 'sacct_verified.txt').write_text(sacct)
    verified = dict(status='completed_actual_reference_equivalence_with_metadata_correction',
        verified_utc=datetime.now(timezone.utc).isoformat(), GPU_job='7286476',
        raw_result_sha256=sha(out / 'completed.json'), plan_sha256=raw['plan_sha256'],
        ordinary_FM_exact=80, fixed_common_reference_exact=80, clean_windows=20, independent_episodes=10,
        actual_source_and_archived_CSV_rows_verified=True,
        repeated_diffusion_draws=4, training_velocity_shape_proven_from_executed_guard_and_fixed_loader=actual,
        raw_shape_field_invalid_and_not_used=raw['velocity_shape'], directly_logged_shape='unavailable; raw field was hardcoded',
        physical_environment_action_dimension=7, padded_training_output_dimension=8,
        masked_valid_action_drift_metrics='unavailable; raw drift statistics include all8 output coordinates and any padded timesteps',
        parameter_buffers_optimizer_frozen_base_and_global_RNG_preserved=True,
        future_RGB_tripwires_passed=2, successful_GPU_allocation_seconds=398,
        cancelled_new_script_guard_error_GPU_seconds=203, combined_new_qualification_GPU_seconds=601,
        median_reference_no_grad_forward_seconds=median(r['reference_forward_seconds'] for r in raw['rows']),
        peak_GPU_allocated_bytes=raw['peak_GPU_allocated_bytes'], peak_GPU_reserved_bytes=raw['peak_GPU_reserved_bytes'],
        optimizer_steps=0, scored_rollouts=0, Shared_writes=0,
        new_training_gradient_and_cold_AdamW_qualification='not run', new_closed_loop='not run',
        scope='No-grad reference equivalence only. Not an alignment or OOD benefit. Shape correction is reporting-only; raw source, raw result and all case results retained.')
    target = out / 'independently_verified.json'; assert not target.exists()
    target.write_text(json.dumps(verified, indent=2) + '\n')
    print(json.dumps(verified, indent=2))


if __name__ == '__main__': main()
