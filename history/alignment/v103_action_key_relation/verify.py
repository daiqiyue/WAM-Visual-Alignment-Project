import json
import os
from pathlib import Path
import numpy as np
import torch
from v33.common import ROOT, digest, now, sha, write
from v97_temporal_correspondence.objective import bidirectional_KL

BASE = Path(__file__).parent


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(2)
    p = json.loads((BASE / 'plan.json').read_text())
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    for name, expected in p['sources'].items(): assert sha(ROOT / name) == expected, name
    rec = json.loads((BASE / 'GPU_completed.json').read_text())
    assert sha(rec['result']) == rec['sha256']
    r = json.loads(Path(rec['result']).read_text())
    assert r['plan_sha256'] == p['identity_sha256'] and len(r['samples']) == 40
    assert r['trainables_unchanged'] and r['frozen_keys_verified']
    assert r['optimizer_updates'] == r['new_rollouts'] == 0 and not r['training_admitted']
    max_error = 0.
    groups = []
    for row in r['samples']:
        assert row['actual_projection_replay_exact'] and row['replay_RNG_unchanged']
        assert row['actual_FM_KV_calls'] == 16
        assert not row['mapping']['GT_future_in_condition'] and not row['teacher_metadata']['teacher_target_in_actor_input']
        assert sha(row['relation_file']) == row['relation_sha256']
        with np.load(row['relation_file'], allow_pickle=False) as arrays:
            a = {k: torch.from_numpy(arrays[k]) for k in arrays.files}
        assert all(x.shape == (1, 2, 64, 64) for k, x in a.items() if k in ['teacher', 'teacher_repeat', 'raw'])
        assert all(a[k].shape == (8, 1, 2, 64, 64) for k in ['k', 'v', 'k_repeat', 'v_repeat'])
        assert all(bool(torch.isfinite(x).all()) for x in a.values())
        raw = float(bidirectional_KL(a['raw'], a['teacher']))
        assert abs(raw - row['raw_H17_KL']) < 5e-5
        key_losses = []
        for kind in ['k', 'v']:
            for layer in range(8):
                if kind == 'k': key_losses.append(float(bidirectional_KL(a[kind][layer], a['teacher'])))
                for cam, name in enumerate(['external', 'wrist']):
                    metric = next(m for m in row['metrics'] if m['kind'] == kind and m['reader'] == layer and m['view'] == name)
                    for key, matrix in [('future_KL', kind), ('repeat_current_KL', kind + '_repeat')]:
                        measured = float(bidirectional_KL(a[matrix][layer, :, cam], a['teacher'][:, cam]))
                        max_error = max(max_error, abs(measured - metric[key]))
                        assert abs(measured - metric[key]) < 5e-5
        assert abs(float(np.mean(key_losses)) - row['key_KL']) < 5e-5
    for split in ['train', 'validation']:
        rows = [x for x in r['samples'] if x['split'] == split]
        assert {x['index'] for x in rows} == {x['index'] for x in p['samples'][split]}
        for kind in ['k', 'v']:
            for view in ['external', 'wrist']:
                selected = [m for row in rows for m in row['metrics'] if m['kind'] == kind and m['view'] == view]
                groups.append(dict(split=split, kind=kind, view=view, windows=len(rows),
                                   episodes=len({x['episode_index'] for x in rows}),
                                   mean_across8reader_future_KL=float(np.mean([x['future_KL'] for x in selected])),
                                   mean_across8reader_repeat_current_KL=float(np.mean([x['repeat_current_KL'] for x in selected]))))
    assert len(r['gradients']) == 20 and len(r['sampler_parity']) == 2
    assert all(x['key_to_current_H17'] > 0 and x['key_to_future_H17'] > 0 and x['key_to_bridges'] > 0 for x in r['gradients'])
    assert sum('key_to_video_LoRA' in x for x in r['gradients']) == 2
    assert all(x.get('key_to_video_LoRA', 1) > 0 and not x['direct_auxiliary_to_action_QV_LoRA'] for x in r['gradients'])
    assert all(x['observer_actions_exact'] and x['after_loss_actions_exact'] and x['actual_sampler_KV_calls'] == 64 for x in r['sampler_parity'])
    result = dict(status='completed_real_actor_key_relation_zero_update_GPU_CPU_verified', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
                  GPU_job=r['GPU_job'], plan_sha256=p['identity_sha256'], GPU_result=rec['result'], GPU_result_sha256=rec['sha256'],
                  maximum_CPU_GPU_metric_difference=max_error, groups=groups,
                  diagnostic_lambda_for_H17gradient5pct_median=float(np.median([.05 * x['action_to_H17'] / x['key_to_H17'] for x in r['gradients']])),
                  lambda_scope='Only20clean train feature-gradient diagnostic, not OOD-tuned or training admission',
                  optimizer_updates=0, new_rollouts=0, training_admitted=False, control_benefit='unmeasured')
    write(BASE / 'completed.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
