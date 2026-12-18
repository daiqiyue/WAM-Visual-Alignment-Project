"""Align coarse per-camera image amplitudes to clean support without replacing phase."""

from argparse import ArgumentParser
import hashlib
from pathlib import Path

import numpy as np
from scipy import fft

from v426_periodic_context_guard import periodic


BASE = Path(__file__).resolve().parent
FIT = BASE / 'calibration.json'
CAMERAS = periodic.CAMERAS
SIZE = 256
RADII = (1., 3., 6., 12., 20.)
FREQ = np.hypot((fft.fftfreq(SIZE) * SIZE)[:, None], (fft.rfftfreq(SIZE) * SIZE)[None])
MASKS = tuple((FREQ >= a) & (FREQ < b) for a, b in zip(RADII[:-1], RADII[1:], strict=True))
MAX_FACTOR = 1.6


def transform(image):
    assert image.shape == (SIZE, SIZE, 3) and image.dtype == np.uint8
    coeff = fft.rfft2(image.astype(np.float32), axes=(0, 1), norm='ortho')
    power = np.abs(coeff) ** 2
    log_amplitude = np.stack([.5 * np.log(np.maximum(power[m].mean(axis=0), 1e-4)) for m in MASKS])
    return coeff, log_amplitude


def departure(value, location, scale):
    distances = np.abs(value - location) / scale
    return float(np.quantile(distances, .75))


def coefficients(buffer, log_amplitude, lower, upper):
    # Multiplication by a positive real number retains the phase and the Hermitian layout.
    gains = np.exp(np.clip(np.clip(log_amplitude, lower, upper) - log_amplitude, -np.log(MAX_FACTOR), np.log(MAX_FACTOR)))
    edited = buffer.copy()
    for mask, gain in zip(MASKS, gains, strict=True):
        edited[mask] *= gain.astype(np.float32)
    return edited


def correct(image, rule):
    coeff, value = transform(image)
    center, scale, lower, upper = (np.asarray(rule[k], dtype=np.float32) for k in ('center', 'scale', 'lower', 'upper'))
    score = departure(value, center, scale)
    if score <= rule['threshold']:
        return image, score
    edited_coeff = coefficients(coeff, value, lower, upper)
    output = np.rint(fft.irfft2(edited_coeff, s=(SIZE, SIZE), axes=(0, 1), norm='ortho')).clip(0, 255).astype(np.uint8)
    return (image if np.array_equal(output, image) else output), score


def fixture():
    y, x = np.indices((SIZE, SIZE))
    image = 120 + 40 * np.cos(2*np.pi*(5*x + 3*y)/SIZE) + 10 * np.cos(2*np.pi*32*x/SIZE)
    image = np.repeat(np.rint(image).astype(np.uint8)[..., None], 3, axis=-1)
    original, amplitudes = transform(image)
    compressed = coefficients(original, amplitudes, amplitudes - 1.0, amplitudes - .3)
    covered = np.logical_or.reduce(MASKS)
    np.testing.assert_array_equal(compressed[~covered], original[~covered])
    phase = compressed[covered] * np.conjugate(original[covered])
    assert np.all(phase.real >= 0) and np.max(np.abs(phase.imag)) <= 1e-6 * phase.real.max()
    rule = dict(center=amplitudes - .8, scale=np.ones_like(amplitudes), lower=amplitudes - 1.5, upper=amplitudes - .3)
    after, score = correct(image, dict(rule, threshold=.05))
    assert after is not image and score > .05
    assert correct(image, dict(rule, threshold=2.0))[0] is image


def fit():
    import cv2

    fixture()
    cv2.setNumThreads(1)
    assert not FIT.exists()
    manifest = periodic.read(periodic.SPLIT)
    root = periodic.ROOT / 'phase1/assets' / manifest['repo_id'] / 'videos/chunk-000'
    train, held = (periodic.episodes(manifest, key) for key in ('train', 'validation'))
    assert (len(train), len(held)) == (308, 71)
    assert not ({r['episode_index'] for r in train} & {r['episode_index'] for r in held})

    def collect(rows):
        statistics = {cam: [] for cam in CAMERAS}
        for row in rows:
            episode = row['episode_index']
            frames = sorted({int((row['length'] - 1) * fraction) for fraction in (0., .25, .5, .75)})
            assert len(frames) == 4
            for cam in CAMERAS:
                path = root / f'observation.images.{cam}' / f'episode_{episode:06d}.mp4'
                values = np.stack([transform(img)[1] for _, img in periodic.samples(path, frames)])
                statistics[cam].append(values)
        return {cam: np.stack(values) for cam, values in statistics.items()}

    by_task = {}
    for task in range(10):
        t = [r for r in train if r['task_index'] == task]
        v = [r for r in held if r['task_index'] == task]
        ordered = sorted(t, key=lambda r: hashlib.sha256(f"v429:{r['episode_index']}".encode()).hexdigest())
        calibration, fitting = ordered[::4], [r for i, r in enumerate(ordered) if i % 4]
        fitted, calibrate, validate = (collect(group) for group in (fitting, calibration, v))
        camera_rules = {}
        for cam in CAMERAS:
            landmarks = fitted[cam].reshape(-1, len(MASKS), 3)
            center = np.median(landmarks, axis=0)
            scale = np.maximum(1.4826 * np.median(np.abs(landmarks - center), axis=0), .12)
            lower, upper = np.quantile(landmarks, (.10, .90), axis=0)
            calibration_scores = [[departure(window, center, scale) for window in episode] for episode in calibrate[cam]]
            threshold = float(np.max(calibration_scores) + .05)
            held_scores = [[departure(window, center, scale) for window in episode] for episode in validate[cam]]
            camera_rules[cam] = dict(center=center.tolist(), scale=scale.tolist(), lower=lower.tolist(), upper=upper.tolist(),
                                     threshold=threshold, calibration_scores=calibration_scores, held_scores=held_scores)
        by_task[task] = dict(fit_ids=[r['episode_index'] for r in fitting], calibration_ids=[r['episode_index'] for r in calibration],
                            held_ids=[r['episode_index'] for r in v], cameras=camera_rules)
    instruction = {periodic.label(r['instruction']): r['task_index'] for r in train + held}
    assert len(instruction) == 10
    triggered = sum(s > cfg['threshold'] for t in by_task.values() for cfg in t['cameras'].values() for row in cfg['held_scores'] for s in row)
    periodic.write_new(FIT, dict(source_sha256=periodic.sha(__file__), split_sha256=periodic.sha(periodic.SPLIT),
                                 loader_sha256=periodic.sha(periodic.__file__), revision=manifest['revision'],
                                 original_dataset=manifest['repo_id'], cameras=CAMERAS, bands=RADII, instructions=instruction,
                                 new_optimizer_updates=0, plus_inputs=0, task_bank=by_task,
                                 held_camera_frame_triggers=triggered))
    print('COARSE_AMPLITUDE_CLEAN_FIT', sum(len(t['fit_ids']) for t in by_task.values()),
          sum(len(t['calibration_ids']) for t in by_task.values()), len(held), triggered, flush=True)


class Operator:
    def __init__(self):
        self.fit = periodic.read(FIT)
        assert self.fit['source_sha256'] == periodic.sha(__file__) and self.fit['loader_sha256'] == periodic.sha(periodic.__file__)
        assert self.fit['new_optimizer_updates'] == self.fit['plus_inputs'] == 0

    def corrected(self, instruction, cam, image):
        key = self.fit['instructions'][periodic.label(instruction)]
        return correct(image, self.fit['task_bank'][str(key)]['cameras'][cam])


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('operation', choices=('fixture', 'fit'))
    {'fixture': fixture, 'fit': fit}[cli.parse_args().operation]()
