"""Detect high-frequency noise from the current frame and leave supported images untouched."""

import cv2
import numpy as np


NEIGHBOURS = np.array([[1,1,1],[1,0,1],[1,1,1]],dtype=np.uint8)
IMPULSE_AMPLITUDE = 40.


def measure(image):
    """Use Haar detail of low-gradient blocks and strict isolated pixel outliers."""
    assert image.shape==(256,256,3) and image.dtype==np.uint8
    rgb = image.astype(np.float32)
    y = rgb @ np.array([.25,.5,.25],dtype=np.float32)
    a,b,c,d = y[::2,::2],y[::2,1::2],y[1::2,::2],y[1::2,1::2]
    coarse = (a+b+c+d)*.25
    smooth = cv2.GaussianBlur(coarse,(5,5),0)
    gx = cv2.Sobel(smooth,cv2.CV_32F,1,0,ksize=3)
    gy = cv2.Sobel(smooth,cv2.CV_32F,0,1,ksize=3)
    texture = (gx*gx+gy*gy).reshape(16,8,16,8).mean((1,3)).reshape(-1)
    smooth_cells = np.argsort(texture,kind="stable")[:64]
    diagonal = ((a-b-c+d)*.5).reshape(16,8,16,8).transpose(0,2,1,3).reshape(256,64)[smooth_cells]
    sigma = np.median(np.abs(diagonal-np.median(diagonal)))/np.float32(.67448975)
    over = np.maximum(rgb-cv2.dilate(rgb,NEIGHBOURS),cv2.erode(rgb,NEIGHBOURS)-rgb)
    isolated = over>IMPULSE_AMPLITUDE
    return np.array([sigma,isolated.any(-1).mean()],dtype=np.float64),isolated


def correct(image, typical, maximum):
    observed,isolated = measure(image)
    # This margin covers rounding of the local noise statistic and isolated-pixel counting.
    flags = observed > maximum+np.array([1.,8/(256*256)])
    if not flags.any():
        return image,dict(score=observed.tolist(),active=[False,False],pixels=0)
    rgb = image.astype(np.float32)
    if flags[1]:
        rgb = np.where(isolated,cv2.medianBlur(image,3),rgb)
    if flags[0]:
        local = cv2.blur(rgb,(3,3))
        detail = rgb-local
        variance = cv2.blur(detail**2,(7,7))
        extra = (8./9.)*max(0.,observed[0]**2-typical[0]**2)
        retained = np.clip(1.-extra/np.maximum(variance,1e-6),.15,1.)
        rgb = local+retained*detail
    updated = np.rint(rgb).clip(0,255).astype(np.uint8)
    count = int(np.count_nonzero((updated!=image).any(-1)))
    return updated if count else image,dict(score=observed.tolist(),active=flags.tolist(),pixels=count)


def fixture():
    # Algorithm fixture only: no synthetic image participates in any model calibration.
    rng = np.random.default_rng(386)
    clean = np.full((256,256,3),128,dtype=np.uint8)
    same,trace = correct(clean,np.zeros(2),np.zeros(2))
    assert same is clean and trace["pixels"]==0
    noise = np.rint(rng.normal(0,15,clean.shape)+clean).clip(0,255).astype(np.uint8)
    fixed,trace = correct(noise,np.zeros(2),np.array([2.,.002]))
    assert trace["active"][0] and fixed.dtype==np.uint8 and fixed.shape==clean.shape
    assert np.mean((fixed.astype(float)-clean)**2)<np.mean((noise.astype(float)-clean)**2)*.65
    impulse = clean.copy(); impulse[::12,::12] = 255
    fixed,trace = correct(impulse,np.zeros(2),np.array([2.,.002]))
    assert trace["active"][1] and np.array_equal(fixed,clean)
