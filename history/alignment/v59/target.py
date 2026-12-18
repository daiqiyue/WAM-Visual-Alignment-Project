"""Loss-only future EEF projection; never an actor input or object mask."""
import numpy as np
import torch


def geometry_target(item, data, calibrations, device):
    assert data.split in ['train', 'validation']
    table, _ = data.episode(item['episode_index'])
    t = item['current_index']
    actual_current = np.asarray(table.iloc[t]['observation.state'], dtype=np.float32)
    assert np.array_equal(actual_current, item['current'].proprio)
    valid_time = t+2 < len(table) and bool(item['future_valid'][0])
    future = np.asarray(table.iloc[min(t+2, len(table)-1)]['observation.state'], dtype=np.float64)[:3]
    matrix = np.asarray(calibrations[str(item['task_index'])]['world_to_pixels_opencv'], dtype=np.float64)
    projected = matrix @ np.r_[future, 1.]
    in_front = bool(projected[2] > 0)
    raw = projected[:2] / projected[2] if in_front else np.array([-100., -100.])
    pixel = np.array([255-raw[0], raw[1]])
    in_image = bool(in_front and np.all(pixel >= 0) and np.all(pixel < 256))
    # Full256->224 area resize then14x14 patches: actual raw pixel centers.
    center = (pixel + .5) * 14/256 - .5
    yy, xx = np.mgrid[:14, :14]
    score = np.exp(-.5*((xx-center[0])**2+(yy-center[1])**2)) if in_image else np.ones((14,14))
    score = score + 1e-12
    score = score / score.sum()
    target = torch.tensor(score.reshape(1,196), dtype=torch.float32, device=device)
    assert not target.requires_grad and bool(torch.isfinite(target).all())
    assert abs(float(target.sum())-1) < 1e-6
    return target, valid_time and in_image, dict(
        sample=item['key'], source='existingclean proprioXYZ at t+2 + officialclean camera metadata',
        future_offset=2, native_query_index_with_state_prefix=3,
        future_EEF_world=future.tolist(), future_opencv_pixel=raw.tolist(),
        target_dataset_pixel=pixel.tolist(), target_patch_center=center.tolist(),
        coordinate_convention='flip_x relative to OpenCVprojection', gaussian_sigma_patches=1,
        future_valid=valid_time, in_front=in_front, in_image=in_image,
        target_entropy_nats=float(-(score*np.log(score)).sum()),
        no_GT_future_in_actor_input=True, not_object_mask_or_contact_label=True)
