"""Measure clean temporal edits on the same isolated 142 observation windows."""

from argparse import ArgumentParser
from collections import defaultdict
import os

import av
import cv2
import numpy as np

from v6.data import Windows
from v33.common import now, sha, write

from .study import BASE, PLAN, checked, temporal_estimates
from v395_causal_sensor_history.probe import rmse


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['SLURM_JOB_ID']
    cv2.setNumThreads(1)
    plan = checked()
    dataset = Windows('validation')
    by_episode = defaultdict(list)
    for index in range(142):
        spec = dataset.spec(index)
        assert spec['split'] == 'validation' and spec['frame'] >= 2
        by_episode[spec['episode_index']].append(spec)

    rows = []
    filenames = {}
    for episode, specs in by_episode.items():
        assert len(specs) == 2
        source = dataset.root / f'videos/chunk-000/observation.images.image/episode_{episode:06d}.mp4'
        filenames[str(source)] = sha(source)
        needed = {s['frame'] - offset for s in specs for offset in range(3)}
        observed = {}
        with av.open(str(source)) as video:
            for i, image in enumerate(video.decode(video=0)):
                if i in needed:
                    observed[i] = image.to_ndarray(format='rgb24')
                if i == max(needed):
                    break
        assert set(observed) == needed
        for item in specs:
            frame = item['frame']
            history = [observed[i] for i in range(frame - 2, frame + 1)]
            current = history[-1]
            low = [cv2.GaussianBlur(x.astype(np.float32), (9, 9), 2.) for x in history]
            apparent_motion = np.maximum(*(np.abs(img - low[-1]).mean(-1) for img in low[:-1])) > 3.
            measures = {}
            for key, changed in zip(('median', 'structural'), temporal_estimates(history), strict=True):
                edit = np.any(changed != current, axis=-1)
                measures[key] = dict(rgb_rmse=rmse(changed, current),
                                     changed_pixels=int(edit.sum()),
                                     motion_pixels_edited=int((edit & apparent_motion).sum()))
            rows.append(dict(**item, apparent_motion_pixels=int(apparent_motion.sum()), measures=measures))
    assert len(rows) == 142 and len(by_episode) == 71 and len({(r['episode_index'], r['frame']) for r in rows}) == 142
    aggregated = {name: dict(median_rgb_rmse=float(np.median([r['measures'][name]['rgb_rmse'] for r in rows])),
                             motion_pixels_edited=sum(r['measures'][name]['motion_pixels_edited'] for r in rows),
                             all_edited_pixels=sum(r['measures'][name]['changed_pixels'] for r in rows))
                  for name in ('median', 'structural')}
    write(BASE / 'clean_history_readback.json', dict(utc=now(), job=os.environ['SLURM_JOB_ID'],
                  plan=plan['identity_sha256'], plan_sha256=sha(PLAN), clean_source_sha256=filenames,
                  rows=rows, aggregated=aggregated, optimizer_updates=0, plus_inputs=0,
                  scope='Image edits on isolated clean episodes, no action scores'))
    print('CLEAN_HISTORY_PIXEL_READBACK', aggregated, flush=True)


if __name__ == '__main__':
    ArgumentParser(description=__doc__).parse_args()
    run()
