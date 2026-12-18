"""CPU native-input parity and original forced-optical cache for all142 windows."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from dataclasses import replace
from .cache import original
from .data import HERE, ROOT, Windows, read


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('SLURM_JOB_ID')
    plan = read(HERE / 'optical_plan.json')
    assert original.digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    for name, expected in plan['sources'].items():
        assert original.sha(ROOT / name) == expected, name
    import torch
    from v14.data import Windows as OldWindows
    from v16.data import AugmentedCache as OldOptical
    from v16.augmentation import augment_current
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    data, old_data, old_optical = Windows(), OldWindows('validation'), OldOptical()
    original_keys = set(plan['original20_samples'])
    arrays, rows, checked, families = [], [], 0, set()
    started = time.monotonic()
    for index in range(142):
        item = data.get(index)
        assert item['key'] == data.sequence[index]
        current = item['current']
        clean = np.stack([current.image, current.wrist_image])
        before = clean.copy()
        if item['key'] in original_keys:
            previous = old_data.get(index)
            assert previous['key'] == item['key']
            for field in ['future_rgb', 'future_valid', 'actions', 'action_mask', 'state']:
                assert np.array_equal(previous[field], item[field]), (index, field)
            for field in ['key', 'episode_index', 'current_index', 'task_index', 'split', 'data_domain', 'RGB_frame_indices']:
                assert previous[field] == item[field], (index, field)
            for field in ['image', 'wrist_image', 'proprio']:
                assert np.array_equal(getattr(previous['current'], field), getattr(current, field)), (index, field)
            assert previous['current'].instruction == current.instruction
            assert np.array_equal(previous['background_current'].image, item['background_current'].image)
            assert np.array_equal(previous['background_current'].wrist_image, item['background_current'].wrist_image)
            augmented, metadata = old_optical.get(item, validation=True)
            checked += 1
            origin = 'unchanged existing original20 forced-optical pixels and metadata'
        else:
            augmented, metadata = augment_current(current, 1900000 + index, force_optical=True)
            if metadata['family'] not in families:
                repeated, repeated_meta = augment_current(current, 1900000 + index, force_optical=True)
                assert metadata == repeated_meta and np.array_equal(repeated.image, augmented.image)
                families.add(metadata['family'])
            origin = 'new current-only original forced-optical function'
        assert np.array_equal(clean, np.stack([current.image, current.wrist_image]))
        assert np.array_equal(before, clean) and np.array_equal(augmented.wrist_image, current.wrist_image)
        assert np.array_equal(augmented.proprio, current.proprio) and augmented.instruction == current.instruction
        assert metadata['seed'] == 1900000 + index and metadata['forced_optical_validation']
        assert not metadata['uses_future'] and metadata['branch'] == 'official_external_optical'
        images = np.stack([augmented.image, augmented.wrist_image])
        assert images.dtype == np.uint8 and images.shape == (2, 256, 256, 3)
        rows.append(dict(sample=item['key'], validation_index=index, augmentation_seed=1900000 + index,
            cache_array_index=len(arrays), augmentation=metadata, origin=origin,
            clean_current_sha256=hashlib.sha256(clean.tobytes()).hexdigest(),
            RGB_sha256=hashlib.sha256(images.tobytes()).hexdigest(),
            proprio_sha256=hashlib.sha256(current.proprio.tobytes()).hexdigest(), instruction=current.instruction))
        arrays.append(images)
    assert checked == 20 and len(rows) == 142 and len(data.episodes_used) == 71
    assert not torch.cuda.is_initialized()
    target = Path(plan['RGB_path'])
    target.parent.mkdir(parents=True, exist_ok=False)
    with target.open('xb') as stream:
        np.savez_compressed(stream, RGB=np.stack(arrays))
    result = dict(passed=True, status='completed_CPU_extended_native_loader_and_forced_optical_cache',
        CPU_job=os.environ['SLURM_JOB_ID'], checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        plan_sha256=plan['identity_sha256'], windows=142, episodes=71,
        original20_native_inputs_labels_future_and_background_exact=True,
        original20_forced_optical_pixels_metadata_reused=True,
        new122_original_forced_optical_windows=True, repeated_new_optical_families=sorted(families),
        action_normalization_unchanged=True, original_camera_order_and_timing=True,
        current_only_augmentation=True, wrist_proprio_instruction_unchanged=True,
        CUDA_initialized=False, new_GPU_jobs=0, new_training_updates=0, new_policy_rollouts=0,
        RGB_path=str(target), RGB_sha256=original.sha(target), bytes=target.stat().st_size,
        elapsed_seconds=time.monotonic() - started, rows=rows,
        original20_model_scalar_parity='not_run; still required on allocated GPU before expanded model scores',
        expanded_model_validation='not_run', goal_achieved=False)
    with (HERE / 'optical_cache_admission.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    # Test the public cache lookup, including independence from future labels.
    from .data import OpticalCache
    saved = OpticalCache()
    for index in [0, 1, 140, 141]:
        item = data.get(index)
        value, metadata = saved.get(item, validation=True)
        altered = dict(item, actions=np.zeros_like(item['actions']), future_rgb=np.zeros_like(item['future_rgb']))
        alternate, alternate_meta = saved.get(altered, validation=True)
        assert metadata == alternate_meta and np.array_equal(value.image, alternate.image)
    with (HERE / 'optical_lookup_future_independence.json').open('x') as stream:
        stream.write(json.dumps(dict(passed=True, actual_lookup_cases=4,
            future_RGB_and_actions_altered_output_unchanged=True, CUDA_initialized=False,
            new_GPU_jobs=0, new_policy_rollouts=0), indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
