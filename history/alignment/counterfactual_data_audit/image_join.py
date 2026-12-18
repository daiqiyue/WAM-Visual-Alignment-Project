"""Compare the already fixed RGB probes; no downloads, renderer, torch or GPU."""
import csv
import datetime
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np


def main():
    base = Path(__file__).resolve().parent
    target = base / 'image_join_result.json'
    assert not target.exists(), 'Preserve this fixed probe result'
    previous = json.loads((base / 'candidate_arrays_result.json').read_text())
    images_path = Path(previous['asset_dir']) / 'candidate_images.npz'
    rows = []
    with np.load(images_path) as images:
        for camera in ['image', 'wrist_image']:
            for frame in previous['image_probe_frames']:
                reference = images[f'{camera}_t{frame}_converted'].astype(np.float32)
                for lag in [-1, 0, 1]:
                    raw = images[f'{camera}_t{frame}_raw_lag{lag}']
                    transforms = [('identity', raw), ('vertical', raw[::-1]),
                                  ('horizontal', raw[:, ::-1]), ('both', raw[::-1, ::-1])]
                    for transform, value in transforms:
                        resized = cv2.resize(value, (reference.shape[1], reference.shape[0]),
                                             interpolation=cv2.INTER_LINEAR).astype(np.float32)
                        error = resized - reference
                        mse = float(np.mean(error ** 2))
                        rows.append(dict(camera=camera, converted_frame=frame, raw_obs_lag=lag,
                                         transform=transform, raw_shape=list(raw.shape),
                                         converted_shape=list(reference.shape),
                                         MAE_0_255=float(np.mean(np.abs(error))),
                                         PSNR_dB=float(10 * np.log10(255 ** 2 / mse)) if mse else None,
                                         exact_RGB=bool(np.array_equal(resized, reference))))
    best = [min([r for r in rows if r['camera'] == camera and r['converted_frame'] == frame],
                key=lambda r: r['MAE_0_255'])
            for camera in ['image', 'wrist_image'] for frame in previous['image_probe_frames']]
    assert len(rows) == 72 and 'torch' not in sys.modules
    result = dict(status='completed_fixed_RGB_probe_not_a_verified_world_state_join',
                  checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  episode=previous['selected_episode'], raw_demo=previous['candidate']['demo'],
                  fixed_frames=previous['image_probe_frames'], metrics=rows, minimum_MAE_probes=best,
                  all_alternatives_retained=True, GPU_used=False, downloads=0,
                  renderer_initialized=False, new_training_pairs=0,
                  source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in [Path(__file__), images_path, base / 'candidate_arrays_result.json']},
                  caveat='Compressed RGB differences do not identify their cause; six probes are one episode, not independent demonstrations. Even a close image match would not verify simulator-state timing.')
    target.write_text(json.dumps(result, indent=2) + '\n')
    with (base / 'image_join_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps(dict(status=result['status'], minimum_MAE_probes=best)), flush=True)


if __name__ == '__main__':
    main()
