"""Independent CPU receipt/source/finiteness checks, no GPU recomputation claim."""
import json
import math
import os
from pathlib import Path
from v33.common import ROOT, sha, write, now

BASE = Path(__file__).parent


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    p = json.loads((BASE / 'plan.json').read_text())
    for name, expected in p['sources'].items():
        assert sha(ROOT / name) == expected, name
    pointer = json.loads((BASE / 'GPU_completed.json').read_text())
    assert sha(pointer['result']) == pointer['sha256']
    result = json.loads(Path(pointer['result']).read_text())
    assert result['plan_sha256'] == p['identity_sha256']
    assert result['optimizer_updates'] == result['new_rollouts'] == result['new_policy_checkpoints'] == 0
    assert result['trainables_unchanged'] and result['policy_training_admitted'] is False
    rows = result['actual_key_gradients']
    assert len(rows) == 20 and {r['index'] for r in rows} == {r['index'] for r in p['samples']['train']}
    for row in rows:
        assert row['actual_K_outputs_equal_replay'] and row['actual_H17_gradient_parity_passed']
        assert row['H17_gradient_relative_L2'] <= p['H17_gradient_relative_L2_maximum']
        assert row['H17_gradient_cosine'] >= p['H17_gradient_cosine_minimum']
        assert row['future_aux_to_current_H17'] > 0 and row['future_aux_to_future_H17'] > 0
        for group in row['groups'].values():
            assert all(math.isfinite(group[key]) and group[key] >= 0 for key in ['action_norm', 'future_aux_norm', 'current_aux_norm', 'video_norm'])
        assert row['groups']['action_QV_LoRA']['future_aux_norm'] == 0
        assert row['groups']['action_QV_LoRA']['current_aux_norm'] == 0
    assert len(result['physical_action_parities']) == len(p['action_parity_train_indices'])
    assert all(r['before_after_loss_physical_actions_exact'] and r['teacher_removed_physical_actions_exact'] for r in result['physical_action_parities'])
    assert result['parameter_only_RAM_restore']['parameters_exact']
    assert result['parameter_only_RAM_restore']['physical_actions_restored_exact']
    assert sha(result['validation']) == result['validation_sha256']
    val = json.loads(Path(result['validation']).read_text())
    assert val['windows'] == 20 and val['episodes'] == 10 and len(val['all_reader_key_metrics']) == 16
    write(BASE / 'completed.json', dict(status='completed_wholeC0_zero_update_GPU_and_CPU_verified',
        utc=now(), CPU_job=os.environ['SLURM_JOB_ID'], GPU_job=result['GPU_job'],
        result=pointer['result'], result_sha256=pointer['sha256'], plan_sha256=p['identity_sha256'],
        source_receipt_metrics_verified=True, CPU_recomputed_GPU_gradient_tensors=False,
        full_nonzero_optimizer_restore='not run', policy_training_admitted=False,
        optimizer_updates=0, new_rollouts=0, new_policy_checkpoints=0))


if __name__ == '__main__':
    main()
