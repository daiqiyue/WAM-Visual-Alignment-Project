"""Recover broad edges using original clean sharpness bounds and current pixels."""

import cv2
import numpy as np


SCALES = (.75, 1.5, 3.2)
TILES = 4


def _grad(x):
    return np.stack([cv2.Sobel(x,cv2.CV_32F,1,0,ksize=3,scale=.125),
                     cv2.Sobel(x,cv2.CV_32F,0,1,ksize=3,scale=.125)],axis=-1)


def measure(image):
    assert image.shape==(256,256,3) and image.dtype==np.uint8
    gray=image.astype(np.float32).mean(-1)
    smoothed=[cv2.GaussianBlur(gray,(0,0),s) for s in SCALES]
    coarse=_grad(smoothed[-1])
    norm=np.sqrt((coarse**2).sum(-1))
    direction=coarse/(norm[...,None]+1e-6)
    dims=(TILES,256//TILES,TILES,256//TILES)
    coarse_energy=(norm**2).reshape(dims).sum((1,3))
    stable=(coarse_energy/((256//TILES)**2))>.2
    scores=[]
    for channel in smoothed[:-1]:
        aligned=np.maximum(0.,(_grad(channel)*direction).sum(-1))
        aligned_energy=(aligned**2).reshape(dims).sum((1,3))
        ratios=np.sqrt(coarse_energy/np.maximum(aligned_energy,1e-6)).clip(0,2.)
        scores.append(np.where(stable,ratios,0.))
    return np.stack(scores).astype(np.float64),(gray,smoothed,norm)


def correct(image,_typical,maximum):
    observed,(gray,smoothed,coarse_gradient)=measure(image)
    allowance=maximum+np.array([.025,.02])[:,None,None]
    stretch=(observed/np.maximum(allowance,.05)-1.).clip(0.,1.)
    active=(stretch>0).all(0)
    trace=dict(score=observed.max((1,2)).tolist(),active=[bool(active.any())]*2,
               active_tiles=int(active.sum()),pixels=0)
    if not active.any():
        return image,trace
    gain=np.where(active,2.0*stretch.min(0),0.).clip(0.,1.25)
    field=cv2.resize(gain.astype(np.float32),(256,256),interpolation=cv2.INTER_LINEAR)
    # Restore already visible transitions while reducing gain on nearly flat regions.
    weight=(coarse_gradient/(coarse_gradient+1.)).clip(0.,1.)
    forward=(gray-smoothed[1])+(.5*(smoothed[1]-smoothed[-1]))
    change=np.rint(field*weight*forward).astype(np.int16)
    values=image.astype(np.int16)
    change=np.clip(change,-values.min(-1),255-values.max(-1))
    trace["pixels"]=int(np.count_nonzero(change))
    if not trace["pixels"]:
        return image,trace
    return (values+change[...,None]).astype(np.uint8),trace


def fixture():
    reference=np.tile(np.array([47,59,71],dtype=np.uint8),(256,256,1))
    for top in range(16,256,64):
        for left in range(16,256,64):
            reference[top:top+32,left:left+32]=np.array([177,189,201],dtype=np.uint8)
    allowed,_=measure(reference)
    assert allowed.shape==(2,4,4) and np.all(allowed>0)
    original,trace=correct(reference,allowed,allowed)
    assert original is reference and not trace["pixels"]
    blurred=cv2.GaussianBlur(reference,(0,0),2.4)
    recovered,trace=correct(blurred,allowed,allowed)
    assert trace["active_tiles"] and trace["pixels"]
    assert ((reference.astype(float)-recovered)**2).mean()<((reference.astype(float)-blurred)**2).mean()
    assert np.array_equal(np.diff(recovered.astype(np.int16),axis=-1),np.diff(blurred.astype(np.int16),axis=-1))
