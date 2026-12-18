"""Verify all six inference-conditioned training gradients and their source."""

from statistics import median
import sys

from v33.common import now, sha, write
from v166_clean_object_motion_readout.probe import read, slurm_done

from .qualify import BASE, checked


def audit(job):
    slurm_done(job)
    p=checked()
    path=BASE/f'GPU_{job}'/'completed.json'
    result=read(path)
    assert result['job']==job and result['plan']==p['identity_sha256']
    assert result['weights_unchanged'] and result['ordinary_action_loss_uses_original_labels']
    assert not result['auxiliary_inputs_include_expert_actions']
    assert result['policy_updates']==result['new_rollouts']==0
    rows=result['gradients']
    assert [r['window'] for r in rows]==p['samples']
    assert all(r['first_query_and_key_bitwise_equal'] and r['direct_wrist_only'] for r in rows)
    for field in ('video_lora_norm','action_q_lora_norm','action_to_aux_ratio'):
        assert min(r[field] for r in rows)>0
    assert .15*median(r['action_to_aux_ratio'] for r in rows)==result['calibration']
    out=BASE/'verified.json'
    assert not out.exists()
    write(out,dict(utc=now(),job=job,source_sha256=sha(path),original_clean_only=True,gradient_windows=len(rows),
        first_actual_inference_step_bitwise=True,auxiliary_expert_actions=False,only_current_wrist_direct=True,
        gradient_ranges={k:[min(r[k] for r in rows),max(r[k] for r in rows)] for k in ('video_lora_norm','action_q_lora_norm')},
        calibration=result['calibration'],new_rollouts=0,policy_updates=0))


if __name__=='__main__':audit(sys.argv[1])
