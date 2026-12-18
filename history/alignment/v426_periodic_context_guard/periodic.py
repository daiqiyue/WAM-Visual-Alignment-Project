"""Clean-calibrated local periodic texture detection and subtraction."""

from argparse import ArgumentParser
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import fft


BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
SPLIT = ROOT / 'dataset_split_v3.json'
FIT = BASE / 'calibration.json'
CAMERAS = ('image', 'wrist_image')
SIZE, TILE = 256, 64
XY = tuple((y, x) for y in range(0, 193, 48) for x in range(0, 193, 48))
WINDOW = np.outer(np.hanning(TILE), np.hanning(TILE)).astype(np.float32)
FREQ_Y, FREQ_X = np.meshgrid(fft.fftfreq(TILE) * TILE, fft.rfftfreq(TILE) * TILE, indexing='ij')
RADIUS = np.hypot(FREQ_Y, FREQ_X)
BAND = (RADIUS >= 3) & (RADIUS <= 13) & (FREQ_X > 0)
MARGIN = .015
MAX_EDIT = 10


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write_new(path, content):
    with Path(path).open('x') as stream:
        json.dump(content, stream, indent=2, allow_nan=False)
        stream.write('\n')


def label(instruction):
    return ' '.join(instruction.casefold().split())


def inspect(image):
    assert image.shape == (SIZE, SIZE, 3) and image.dtype == np.uint8
    gray = image.mean(axis=2, dtype=np.float32)
    patches = np.stack([gray[y:y+TILE, x:x+TILE] for y, x in XY])
    patches -= (patches * WINDOW).sum(axis=(1, 2), keepdims=True) / WINDOW.sum()
    spectrum = fft.rfft2(patches * WINDOW)
    values = spectrum[:, BAND]
    power = np.abs(values) ** 2
    peak_index = power.argmax(axis=1)
    peak = power[np.arange(len(XY)), peak_index]
    amplitude = 2 * np.sqrt(peak) / WINDOW.sum()
    scores = (peak / np.maximum(power.sum(axis=1), 1.)) * np.minimum(amplitude / 5., 1.)
    frequencies = np.c_[FREQ_Y[BAND][peak_index], FREQ_X[BAND][peak_index]]
    signal = values[np.arange(len(XY)), peak_index] * (2 / WINDOW.sum())
    return float(np.partition(scores, -2)[-2]), scores, frequencies, signal


def correct(image, threshold, analysis=None):
    score, local, frequencies, coefficients = inspect(image) if analysis is None else analysis
    if score <= threshold:
        return image, score
    accumulation = np.zeros((SIZE, SIZE), dtype=np.float32)
    weights = np.zeros_like(accumulation)
    yy, xx = np.indices((TILE, TILE), dtype=np.float32)
    for index, (y, x) in enumerate(XY):
        roi = np.s_[y:y+TILE, x:x+TILE]
        weights[roi] += WINDOW
        if local[index] > threshold:
            dy, dx = frequencies[index]
            phase = 2 * np.pi / TILE * (yy * dy + xx * dx)
            component = np.real(coefficients[index] * np.exp(1j * phase))
            accumulation[roi] += WINDOW * component
    # Taper isolated borders and preserve every within-pixel RGB channel difference.
    common = np.rint(-accumulation / np.maximum(weights, .2)).clip(-MAX_EDIT, MAX_EDIT).astype(np.int16)
    common = np.clip(common, -image.min(axis=-1).astype(np.int16), 255 - image.max(axis=-1).astype(np.int16))
    if not common.any():
        return image, score
    return (image.astype(np.int16) + common[..., None]).astype(np.uint8), score


def fixture():
    y, x = np.indices((SIZE, SIZE))
    image = np.round(117 + 14 * np.cos(2 * np.pi * (5 * x + 3 * y) / TILE)).astype(np.uint8)
    image = np.stack((image + 10, image, image - 11), axis=-1)
    before, *_ = inspect(image)
    edited, measured = correct(image, .12)
    assert measured == before > .12 and inspect(edited)[0] < before
    np.testing.assert_array_equal(np.diff(edited.astype(np.int16), axis=-1), np.diff(image.astype(np.int16), axis=-1))
    assert np.abs(image.astype(np.int16) - edited).max() == MAX_EDIT
    flat = np.full(image.shape, 100, dtype=np.uint8)
    assert correct(flat, .12)[0] is flat and correct(image, 1.)[0] is image


def episodes(manifest, split):
    return sorted((e for e in manifest['episodes'] if e['split'] == split and e['length'] >= 9),
                  key=lambda e: (e['task_index'], e['episode_index']))


def samples(path, selected):
    import av
    import cv2

    remaining = set(selected)
    with av.open(str(path)) as video:
        for index, frame in enumerate(video.decode(video=0)):
            if index not in remaining:
                continue
            rgb = frame.to_ndarray(format='rgb24')
            if rgb.shape != (SIZE, SIZE, 3):
                rgb = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
            yield index, np.ascontiguousarray(rgb)
            remaining.remove(index)
            if not remaining:
                return
    raise ValueError(f'{path} missing requested frame indices: {remaining}')


def fit():
    import cv2

    cv2.setNumThreads(1)
    assert not FIT.exists()
    fixture()
    manifest = read(SPLIT)
    root = ROOT / 'phase1/assets' / manifest['repo_id'] / 'videos/chunk-000'
    train, held = (episodes(manifest, split) for split in ('train', 'validation'))
    assert (len(train), len(held)) == (308, 71)
    assert not ({r['episode_index'] for r in train} & {r['episode_index'] for r in held})

    def collect(rows):
        records = []
        for row in rows:
            ep = row['episode_index']
            selected = sorted({int((row['length']-1)*p) for p in (0., .25, .5, .75)})
            assert len(selected) == 4
            by_cam = {}
            for cam in CAMERAS:
                path = root / f'observation.images.{cam}' / f'episode_{ep:06d}.mp4'
                by_cam[cam] = {index: inspect(image)[0] for index, image in samples(path, selected)}
            records.append(dict(task=row['task_index'], episode=ep, frames=selected, scores=by_cam))
        return records

    calibration = collect(train)
    thresholds = defaultdict(dict)
    for task in range(10):
        matching = [r for r in calibration if r['task'] == task]
        for cam in CAMERAS:
            thresholds[task][cam] = max(max(r['scores'][cam].values()) for r in matching) + MARGIN
    validation = collect(held)
    triggers = [(r['episode'], t, cam) for r in validation for cam in CAMERAS
                for t, value in r['scores'][cam].items() if value > thresholds[r['task']][cam]]
    instructions = {label(r['instruction']): r['task_index'] for r in train + held}
    assert len(instructions) == 10
    result = dict(source_sha256=sha(__file__), split_sha256=sha(SPLIT), dataset=manifest['repo_id'],
                  revision=manifest['revision'], cameras=CAMERAS, tasks=instructions, thresholds=thresholds,
                  train=calibration, held=validation, held_triggers=triggers, optimizer_updates=0, plus_inputs=0,
                  protocol='max observed train score plus fixed 0.015 per task and camera; apply only above cutoff')
    write_new(FIT, result)
    print('PERIODIC_TEXTURE_CALIBRATED', len(calibration), len(validation), len(triggers), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('operation', choices=('fixture', 'fit'))
    {'fixture': fixture, 'fit': fit}[cli.parse_args().operation]()
