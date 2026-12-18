"""CPU-only feasibility of clean-proprioception geometric attention targets."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import av
import cv2
import numpy as np
import pandas as pd
from v33.common import ROOT, SHARED, digest, now, sha, write
from v34 import safe_storage

BASE = Path(__file__).resolve().parent


def normalize(text):
    return re.sub(r'[_\s]+', ' ', text).strip().lower()


def project(matrix, position):
    value = matrix @ np.r_[position, 1.]
    if value[2] <= 0:
        return None
    return (value[:2] / value[2]).tolist()


def main():
    plan = json.loads((BASE / 'plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    safe_storage.BASE = BASE
    storage = safe_storage.storage_check(10_000_000)
    output = SHARED / 'assets/cosmos_visual_alignment/v58_eef_projection/diagnostic_v1'
    output.mkdir(parents=True, exist_ok=False)
    (BASE / 'results').symlink_to(output, target_is_directory=True)
    split = json.loads((ROOT / 'dataset_split_v3.json').read_text())
    data_root = ROOT / 'phase1/assets' / split['repo_id']
    metadata = json.loads((data_root / 'meta/info.json').read_text())
    assert metadata['features']['observation.state']['shape'] == [8]
    assert not any('depth' in key or 'object' in key or 'environment' in key for key in metadata['features'])
    package = ROOT / 'phase1/vendor/LIBERO'
    os.environ['LIBERO_CONFIG_PATH'] = str(ROOT / 'phase1/configs/libero')
    sys.path.insert(0, str(package))
    from libero.libero.envs.env_wrapper import ControlEnv
    import libero.libero.envs.env_wrapper as wrapper
    assert Path(wrapper.__file__).is_relative_to(package)
    from robosuite.utils.camera_utils import get_camera_transform_matrix, get_camera_intrinsic_matrix, get_camera_extrinsic_matrix
    calibrations, rows, schemata = [], [], {}
    colors = [(255, 80, 80), (80, 255, 80), (80, 180, 255), (255, 80, 255)]
    transforms = [('opencv', lambda p: p), ('flip_y', lambda p: [p[0], 255-p[1]]),
                  ('flip_x', lambda p: [255-p[0], p[1]]), ('flip_xy', lambda p: [255-p[0], 255-p[1]])]
    for task in range(10):
        episodes = [e for e in split['episodes'] if e['split'] == 'train' and e['task_index'] == task]
        selected = sorted(episodes, key=lambda e: digest(['v58_train_projection', e['episode_index']]))[:2]
        assert [e['episode_index'] for e in selected] == plan['selected_train_episodes'][str(task)]
        language = normalize(selected[0]['instruction'])
        matching = []
        for bddl in (package / 'libero/libero/bddl_files/libero_10').glob('*.bddl'):
            match = re.search(r'\(:language\s+(.*?)\)', bddl.read_text(), re.S)
            if match and normalize(match.group(1)) == language:
                matching.append(bddl)
        assert len(matching) == 1, (language, matching)
        env = ControlEnv(bddl_file_name=str(matching[0]), use_camera_obs=False,
                         has_renderer=False, has_offscreen_renderer=False, hard_reset=False)
        try:
            assert env.env.has_renderer is False and env.env.has_offscreen_renderer is False
            assert env.env.use_camera_obs is False
            # No set_init_state, rollout, step, RGB render or policy operation.
            env.sim.forward()
            matrix = get_camera_transform_matrix(env.sim, 'agentview', 256, 256)
            calibration = dict(train_task_index=task, instruction=selected[0]['instruction'],
                bddl=str(matching[0]), bddl_sha256=sha(matching[0]),
                K=get_camera_intrinsic_matrix(env.sim, 'agentview', 256, 256).tolist(),
                camera_to_world_opencv=get_camera_extrinsic_matrix(env.sim, 'agentview').tolist(),
                world_to_pixels_opencv=matrix.tolist(), use_camera_obs=False,
                has_renderer=False, has_offscreen_renderer=False,
                no_eval_or_demonstration_physical_state_used=True)
            calibrations.append(calibration)
            write(output / f'calibration_task{task:02d}.json', calibration)
        finally:
            env.close()
        tiles = []
        for episode in selected:
            index, length = episode['episode_index'], episode['length']
            table = pd.read_parquet(data_root / f'data/chunk-000/episode_{index:06d}.parquet')
            assert len(table) == length
            schemata[str(index)] = list(table.columns)
            state = np.stack(table['observation.state'].to_numpy())
            assert state.shape == (length, 8) and np.isfinite(state).all()
            times = [int((length-1)*fraction) for fraction in [.25, .5, .75]]
            assert all(t+2 < length for t in times)
            frames = {}
            with av.open(str(data_root / f'videos/chunk-000/observation.images.image/episode_{index:06d}.mp4')) as container:
                for t, frame in enumerate(container.decode(video=0)):
                    if t in times:
                        frames[t] = frame.to_ndarray(format='rgb24')
            assert set(frames) == set(times)
            for t in times:
                current = project(matrix, state[t, :3])
                future = project(matrix, state[t+2, :3])
                record = dict(train_task_index=task, episode_index=index, frame=t, future_offset=2,
                    current_EEF_world=state[t, :3].tolist(), future_EEF_world=state[t+2, :3].tolist(),
                    current_opencv_pixel=current, future_opencv_pixel=future,
                    future_in_front=future is not None,
                    future_in_image=future is not None and all(0 <= x < 256 for x in future),
                    coordinate_convention_selected=False)
                rows.append(record)
                tile = cv2.cvtColor(frames[t], cv2.COLOR_RGB2BGR)
                for (label, transform), color in zip(transforms, colors):
                    for point, radius in [(current, 5), (future, 3)]:
                        if point is None:
                            continue
                        pixel = np.rint(transform(point)).astype(int)
                        if np.all(pixel >= 0) and np.all(pixel < 256):
                            cv2.circle(tile, tuple(pixel), radius, color, 1, cv2.LINE_AA)
                banner = np.zeros((45, 256, 3), np.uint8)
                cv2.putText(banner, f'train e{index} f{t}  T0:ring / +2:dot', (3, 12), cv2.FONT_HERSHEY_SIMPLEX, .35, (255,255,255), 1)
                for col, ((label, _), color) in enumerate(zip(transforms, colors)):
                    cv2.putText(banner, label, (3+(col%2)*128, 26+(col//2)*14), cv2.FONT_HERSHEY_SIMPLEX, .36, color, 1)
                tiles.append(np.concatenate([banner, tile], axis=0))
        panel = np.concatenate([np.concatenate(tiles[:3], axis=1), np.concatenate(tiles[3:], axis=1)], axis=0)
        assert cv2.imwrite(str(output / f'train_projection_task{task:02d}.png'), panel)
        write(BASE / 'status.json', dict(status='running_CPU_projection_audit', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
              completed_tasks=task+1, planned_tasks=10, new_policy_updates=0, new_rollouts=0))
        print(json.dumps(dict(completed_task=task, image_examples=len(rows))), flush=True)
    assert len(rows) == 60 and len(calibrations) == 10
    value = dict(status='completed_CPU_geometry_feasibility_not_policy', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=plan['identity_sha256'], clean_train_episodes=20, train_windows=60,
        current_dataset_features=metadata['features'], actual_parquet_columns=schemata,
        full_simulator_or_object_states_available=False, depth_available=False,
        privileged_camera_metadata='Officialclean LIBERO calibration derived by CPU model construction, not contained in8Dproprio. No Plus package/states/images or new renderedRGB used. Any later method must disclose this additional metadata.',
        calibrations=calibrations, all_projection_examples=rows,
        future_EEF_in_front=sum(r['future_in_front'] for r in rows), future_EEF_in_image=sum(r['future_in_image'] for r in rows),
        source_of_targets='Existingclean train proprioXYZ at t and t+2 only; not object masks or contact labels.',
        coordinate_convention='All four flips preserved for audit; not selected. Actual AV1 preprocessing convention/EEF-site image correspondence must be verified before policy training.',
        new_GPU_compute=0, new_teacher_encoding=0, new_rendered_RGB=0, new_policy_updates=0, new_rollouts=0,
        shared_storage=storage, policy_training_admitted=False)
    write(output / 'summary.json', value)
    write(BASE / 'completed.json', dict(status='completed', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'], summary_sha256=sha(output / 'summary.json')))
    write(BASE / 'status.json', dict(status='completed_CPU_requires_actual_image_review_no_policy_admission', utc=now(), CPU_job=os.environ['SLURM_JOB_ID']))


if __name__ == '__main__':
    main()
