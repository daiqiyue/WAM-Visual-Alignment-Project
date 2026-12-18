"""Calibrate spatial-band luminance without altering the color differences of a pixel."""

import cv2
import numpy as np


SCALES = (.9, 2., 4.5, 9.)
TILES = 4


def _local_energy(detail, weights):
    layout = (TILES, 256//TILES, TILES, 256//TILES)
    power = (detail*detail*weights).reshape(layout).sum((1,3))
    size = weights.reshape(layout).sum((1,3))
    return np.sqrt(power/np.maximum(size,1e-8))


def measure(image):
    assert image.shape==(256,256,3) and image.dtype==np.uint8
    raw = image.astype(np.float32)
    smooth = [raw, *(cv2.GaussianBlur(raw,(0,0),s) for s in SCALES)]
    coarse = smooth[-1].mean(-1)
    gradient = (cv2.Sobel(coarse,cv2.CV_32F,1,0)**2 + cv2.Sobel(coarse,cv2.CV_32F,0,1)**2)**.5
    coarse_weight = gradient/(np.median(gradient)+1.)
    details,weights,scores = [],[],[]
    for fine,smooth_image in zip(smooth[:-1],smooth[1:],strict=True):
        residual = fine-smooth_image
        luminance = residual.mean(-1)
        chroma = np.sqrt(np.mean((residual-luminance[...,None])**2,axis=-1))
        chroma_weight = chroma/(np.median(chroma)+1.)
        weight = 1./(1.+coarse_weight**2+chroma_weight**2)
        scores.append(_local_energy(luminance,weight))
        weights.append(weight)
        details.append(luminance)
    return np.stack(scores).astype(np.float64),(details,weights)


def correct(image, typical, maximum):
    observed,(details,weights) = measure(image)
    # A conservative allowance on the per-task extrema keeps close-to-clean frames on the raw path.
    allowed = np.maximum(1.1*maximum,maximum+.5)
    active = observed>allowed
    flags = active.reshape(len(SCALES),-1).any(1).tolist()
    trace = dict(score=observed.max((1,2)).tolist(),active=flags,pixels=0,
                 active_tiles=active.sum((1,2)).tolist())
    if not active.any():
        return image,trace
    total_change = np.zeros(image.shape[:2],dtype=np.float32)
    for band,(detail,weight) in enumerate(zip(details,weights,strict=True)):
        if not flags[band]:
            continue
        ratios = (1.-allowed[band]/np.maximum(observed[band],1e-8)).clip(0.,.8)
        field = cv2.resize(ratios.astype(np.float32),(256,256),interpolation=cv2.INTER_LINEAR)
        total_change -= field*detail*np.sqrt(weight)
    values = image.astype(np.int16)
    # Use one integer shift for R, G and B, including at saturated pixels.
    shift = np.clip(np.rint(total_change).astype(np.int16),-values.min(-1),255-values.max(-1))
    trace["pixels"] = int(np.count_nonzero(shift))
    if not trace["pixels"]:
        return image,trace
    return (values+shift[...,None]).astype(np.uint8),trace


def fixture():
    rng = np.random.default_rng(387)
    plain = np.tile(np.array([115,128,141],dtype=np.uint8),(256,256,1))
    scores,_ = measure(plain)
    assert scores.shape==(4,4,4) and np.max(scores)<1e-3
    unchanged,trace = correct(plain,scores,scores)
    assert unchanged is plain and trace["pixels"]==0
    pattern = cv2.resize(rng.normal(0,20,(40,40)).astype(np.float32),(256,256),interpolation=cv2.INTER_LINEAR)
    corrupt = np.rint(plain+pattern[...,None]).clip(0,255).astype(np.uint8)
    updated,trace = correct(corrupt,scores,scores)
    assert any(trace["active"][1:]) and trace["pixels"]>0
    assert np.mean((updated.astype(float)-plain)**2)<np.mean((corrupt.astype(float)-plain)**2)*.7
    assert np.array_equal(np.diff(updated.astype(np.int16),axis=-1),np.diff(corrupt.astype(np.int16),axis=-1))
    assert updated.dtype==np.uint8 and updated.shape==plain.shape
