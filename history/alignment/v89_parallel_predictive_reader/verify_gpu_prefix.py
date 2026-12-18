"""Independent CPU inspection of the full-C0 zero-update probe."""
import hashlib
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent / 'execution_native_prefix_v2'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(8 << 20), b''):
            h.update(c)
    return h.hexdigest()


def main():
    p = json.loads((BASE / 'GPU_plan.json').read_text())
    for path, expected in p['sources'].items():
        assert sha(path) == expected, path
    receipt = json.loads((BASE / 'GPU_completed.json').read_text())
    assert sha(receipt['result']) == receipt['sha256']
    r = json.loads(Path(receipt['result']).read_text())
    assert r['status'] == 'completed_full_C0_zero_update_interface'
    assert r['plan_sha256'] == sha(BASE / 'GPU_plan.json')
    assert r['optimizer_updates'] == r['new_rollouts'] == 0
    for field in ['initial_native_memory_all8_equal_H17', 'original_C0_weights_unchanged',
                  'normalized_sampler_positions_RNG_bitwise_exact', 'teacher_loss_only',
                  'synthetic_fixture_restored_to_zero', 'final_C0_sampler_exact']:
        assert r[field], field
    assert len(r['paired_clean_training_windows']) == 4
    for row in r['paired_clean_training_windows']:
        assert row['normalized_sampler_bitwise_exact'] and row['RNG_after_sampler_exact'] and row['action_positions_exact']
        assert [v['reader'] for v in row['routes']] == list(range(8)) * 4
        assert row['native_reference_query_lengths'] == [9] * 32
        assert [v['query_length'] for v in row['routes']] == row['native_reference_query_lengths']
    assert len(r['zero_initial_output_projection_action_gradient']) == 8
    assert all(x > 0 for x in r['zero_initial_output_projection_action_gradient'])
    assert r['zero_initial_action_to_state_gradient'] == 0
    assert all(x > 0 for x in r['real_clean_visual_supervision_gradients'].values())
    assert all(x > 0 for x in r['synthetic_open_branch_action_gradients'].values())
    assert not r['real_teacher_metadata']['teacher_target_in_actor_input']
    out = dict(status='completed_GPU_CPU_verified_zero_updates_only', CPU_job=os.environ.get('SLURM_JOB_ID'),
        GPU_job=r['GPU_job'], result=receipt['result'], result_sha256=receipt['sha256'],
        optimizer_updates=0,new_rollouts=0,training_admitted=False,
        limits='Actual full-C0 initialization/gradient qualification. No learning, nonzero-optimizer restore, or control/OOD result.')
    (BASE / 'CPU_GPU_verified.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)


if __name__ == '__main__':
    main()
