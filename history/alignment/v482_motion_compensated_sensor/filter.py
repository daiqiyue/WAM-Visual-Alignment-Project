"""Causal exterior-camera denoising at the policy's existing replanning cadence."""

import cv2
import numpy as np


SIZE = 256
FLOW_SIZE = 128
MIN_COVERAGE = .15
FRAME_LAGS = (16, 8, 0)
FLOW_LIMIT = 14.
CYCLE_LIMIT = 1.25
STRUCTURE_LIMIT = 45.


def normalized_gray(image):
    downsampled = cv2.resize(image, (FLOW_SIZE, FLOW_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(downsampled, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean = cv2.GaussianBlur(gray, (0, 0), 6)
    residual = gray - mean
    scale = np.sqrt(cv2.GaussianBlur(residual ** 2, (0, 0), 6) + 36.)
    return np.rint(np.clip(128 + 42 * residual / scale, 0, 255)).astype(np.uint8)


def flow_from(target, source):
    return cv2.calcOpticalFlowFarneback(target, source, None, .5, 4, 19, 4, 5, 1.2, 0)


def sample(array, x, y):
    return cv2.remap(array, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def align(previous, current_gray, small_x, small_y, full_x, full_y):
    older = normalized_gray(previous)
    flow = flow_from(current_gray, older)
    reverse = flow_from(older, current_gray)
    vectors = flow + sample(reverse, small_x + flow[..., 0], small_y + flow[..., 1])
    displacement = np.linalg.norm(flow, axis=-1)
    valid = (np.linalg.norm(vectors, axis=-1) <= CYCLE_LIMIT) & (displacement <= FLOW_LIMIT)
    structure = cv2.absdiff(sample(older, small_x + flow[..., 0], small_y + flow[..., 1]), current_gray)
    valid &= cv2.blur(structure, (3, 3)) <= STRUCTURE_LIMIT
    valid = cv2.resize(valid.astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST).astype(bool)
    dense = cv2.resize(flow, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR) * (SIZE / FLOW_SIZE)
    x, y = full_x + dense[..., 0], full_y + dense[..., 1]
    valid &= (x >= 0) & (y >= 0) & (x <= SIZE - 1) & (y <= SIZE - 1)
    return sample(previous, x, y), valid


def estimates(frames):
    """Return same-cadence median, aligned median, and one scalar for clean-only calibration."""
    earlier, recent, current = frames
    assert all(x.dtype == np.uint8 and x.shape == (SIZE, SIZE, 3) for x in frames)
    median = np.sort(np.stack(frames, axis=0), axis=0)[1]
    if np.array_equal(earlier, current) and np.array_equal(recent, current):
        return median, current, 0., 1.
    gray = normalized_gray(current)
    small_x, small_y = np.meshgrid(np.arange(FLOW_SIZE, dtype=np.float32), np.arange(FLOW_SIZE, dtype=np.float32))
    full_x, full_y = np.meshgrid(np.arange(SIZE, dtype=np.float32), np.arange(SIZE, dtype=np.float32))
    a, valid_a = align(earlier, gray, small_x, small_y, full_x, full_y)
    b, valid_b = align(recent, gray, small_x, small_y, full_x, full_y)
    supported = valid_a & valid_b
    coverage = float(supported.mean())
    if coverage < MIN_COVERAGE:
        return median, current, 0., coverage
    estimate = np.sort(np.stack([a, b, current], axis=0), axis=0)[1]
    aligned = np.where(supported[..., None], estimate, current)
    delta = np.abs(estimate.astype(np.int16) - current.astype(np.int16)).mean(-1)
    score = float(np.quantile(delta[supported], .90))
    return median, aligned, score, coverage


def fixture():
    rng = np.random.default_rng(482)
    current = cv2.GaussianBlur(rng.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8), (5, 5), .9)
    old = np.roll(current, 12, axis=1).copy()
    recent = np.roll(current, 6, axis=1).copy()
    direct, warped, _, support = estimates((old, recent, current))
    region = np.s_[32:-32, 32:-32]
    def pixel_error(value):
        return np.mean(abs(value[region].astype(np.float32) - current[region]))
    assert support > .6 and pixel_error(warped) < .5 * pixel_error(direct)
    direct, warped, score, support = estimates((current, current, current))
    assert np.array_equal(direct, current) and np.array_equal(warped, current) and score == 0 and support == 1
