"""Measure the same short phase contrast using only raw patch RGB."""

from pathlib import Path
from statistics import median

import av
import numpy as np
from PIL import Image

from v33.common import now, sha, write
from v506_paired_visual_readout.archive_readout import relation, unit

from .probe import HERE, PLAN, checked


def decode(path, indices):
    frames = {}
    with av.open(str(path)) as video:
        for i,frame in enumerate(video.decode(video=0)):
            if i in indices:
                frames[i] = frame.to_ndarray(format='rgb24')
            if len(frames)==len(indices):
                break
    assert set(frames)==indices
    return frames


def patch_rgb(frame):
    image = Image.fromarray(frame).resize((292,292),resample=Image.Resampling.BILINEAR)
    crop = np.asarray(image.crop((18,18,274,274)),dtype=np.float64)/255
    return crop.reshape(8,32,8,32,3).mean(axis=(1,3)).reshape(64,3)


def main():
    p = checked()
    sources,rows = {},[]
    for sample in p['samples']:
        endpoints = sample['endpoints']
        if endpoints is None:
            continue
        required = {e+d for e in endpoints for cadence in (p['cadence'],p['alternative']) for d in cadence}
        repo = Path(sample['parquet']).parents[2]
        episode = sample['episode']
        row = dict(episode=episode,task=sample['task'],views={})
        for cam,view in (('image','external'),('wrist_image','wrist')):
            path = repo/f'videos/chunk-000/observation.images.{cam}/episode_{episode:06d}.mp4'
            sources[str(path)] = sha(path)
            pixels = {i:patch_rgb(f) for i,f in decode(path,required).items()}
            pairs = []
            for cadence in (p['cadence'],p['alternative']):
                desc = []
                for e in endpoints:
                    x = unit(np.concatenate([pixels[e+d] for d in cadence],axis=1))
                    gram = x@x.T
                    desc.append(relation(gram,gram))
                pairs.append(np.stack(desc))
            original,offset = pairs
            between = float(np.square(original[1]-original[0]).mean()**.5)
            jitter = float(np.square(original-offset).mean(axis=(1,2)).max()**.5)
            assert np.isfinite(between) and np.isfinite(jitter)
            row['views'][view] = dict(between=between,same_current_cadence_change=jitter,gap=between-jitter,
                                      ratio=between/jitter if jitter>1e-10 else None)
        rows.append(row)
    assert len(rows)==sum(r['endpoints'] is not None for r in p['samples'])
    counts = {}
    for view in ('external','wrist'):
        scores = [r['views'][view] for r in rows]
        counts[view] = dict(separated=sum(s['gap']>0 for s in scores),median_gap=median(s['gap'] for s in scores),
                            median_ratio=median(s['ratio'] for s in scores if s['ratio'] is not None))
    report = HERE/'raw_rgb_verified.json'
    assert not report.exists()
    write(report,dict(utc=now(),plan=p['identity_sha256'],plan_sha256=sha(PLAN),source_sha256=sha(__file__),rows=rows,
                      input_video_sha256=sources,summary=counts,optimizer_updates=0,new_rollouts=0))
    print('SHORT_PHASE_RAW_RGB_VERIFIED',counts,flush=True)


if __name__=='__main__':
    main()
