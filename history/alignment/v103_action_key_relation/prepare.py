"""Reuse the original clean forty windows; lock sources and actual capacity."""
import json
import os
from pathlib import Path
from v33.common import ROOT, now, sha, digest, write
from v34 import safe_storage

BASE = Path(__file__).parent


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not (BASE / 'plan.json').exists()
    original = json.loads((ROOT / 'alignment/v97_temporal_correspondence/plan.json').read_text())
    main_plan = json.loads((ROOT / 'alignment/v99_native_relation_main/plan.json').read_text())
    sources = main_plan['sources'].copy()
    sources['alignment/v99_native_relation_main/plan.json'] = sha(ROOT / 'alignment/v99_native_relation_main/plan.json')
    for path in BASE.iterdir():
        if path.suffix in ['.py', '.sbatch']:
            sources[str(path.relative_to(ROOT))] = sha(path)
    for name, expected in sources.items():
        assert sha(ROOT / name) == expected, name
    safe_storage.BASE = BASE
    capacity = safe_storage.storage_check(main_plan['all_new_reservation_bytes'] + 256_000_000)
    value = dict(utc=now(), version='v103_real_actor_fixed_key_relation_zero_update', sources=sources,
                 samples=original['samples'], gradient_train_indices=original['gradient_train_indices'],
                 selection='Exact v97 clean20train/20validation selection, unchanged before inspecting projected metrics',
                 runtime='Independent releasedC0, same native784/8residualbridges/actionQVLoRA/videoLoRA as v98/v99; no new actor parameters',
                 candidate='BidirectionalKL temperature0.1 between current/future spatial relations after eight actual frozen action to_k projections and the existing VJEPA2 teacher relation. Mean across8readers. Value projections and rawH17 are diagnostics only.',
                 projection_location='Real diffusersAttention to_k/to_v output, before per-head reshape; channels concatenated across heads. This is not query-conditioned attention-weight alignment.',
                 target='Same train-standardized four-frame current and mean near[2,4,6,8] real clean clips; teacher exclusively in comparison/loss',
                 spatial_mapping=original['crop_mapping'],
                 metrics=['rawH17_futureKL', 'key_futureKL_per8reader_and_view', 'value_futureKL_per8reader_and_view',
                          'key_repeat_current_futureKL', 'value_repeat_current_futureKL', 'teacher_repeat_current_futureKL'],
                 gradient_scope='All20train H17current/future and8bridge output-layer gradients; two fixed cases videoLoRA gradients and fixed-seed actual actions. Frozen keys cannot absorb auxiliary loss into a learned projector.',
                 tests=['actualKVhooks removed in finally', 'direct projection replay equals actualKV tensors exactly',
                        'projection replay consumes no RNG', 'fixed-seed physical actions equal with/without hooks',
                        'parameters unchanged', 'CPU recomputation of all saved relation metrics with fixed5e-5 tolerance'],
                 optimizer_updates=0, new_rollouts=0, training_admitted=False, maximum_new_shared_bytes=256_000_000,
                 original_main_and_eval_reservation_retained=main_plan['all_new_reservation_bytes'], capacity=capacity,
                 decision='Only zero-update feasibility. No policy training or automatic extension; first complete existing native5000 and clean/OOD comparison.',
                 scope='Own proposed adaptation, not an original paper reproduction; no OOD images or perturbation augmentation in fitting/measurement.')
    value['identity_sha256'] = digest(value)
    write(BASE / 'plan.json', value)
    write(BASE / 'prepare_completed.json', dict(status='completed_fixed_clean_source_capacity_lock',
          CPU_job=os.environ['SLURM_JOB_ID'], plan_sha256=value['identity_sha256'], new_training_updates=0, new_rollouts=0))
    print('KEY_SPACE_FEASIBILITY_LOCKED', flush=True)


if __name__ == '__main__':
    main()
