"""Batch the existing RNG calls and replay the existing RGB assignments."""

import ctypes
from pathlib import Path

import numpy as np
from skimage.filters import gaussian


LEVELS = ((0.5,1,3),(0.7,1,3),(0.9,2,3),(1.0,2,2),(1.1,3,2),
          (1.3,3,2),(1.5,4,2),(1.8,4,2),(2.2,5,1),(2.5,5,1))


def same_rng(left,right):
    return left[0]==right[0] and np.array_equal(left[1],right[1]) and left[2:]==right[2:]


def build_fast(path,original):
    lib=ctypes.CDLL(str(Path(path).resolve()))
    kernel=lib.replay_glass_rgb
    kernel.argtypes=[np.ctypeslib.ndpointer(dtype=np.uint8,ndim=3,flags=('C_CONTIGUOUS','WRITEABLE')),
                     np.ctypeslib.ndpointer(dtype=np.int64,ndim=4,flags='C_CONTIGUOUS'),
                     ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int]
    kernel.restype=ctypes.c_int

    def glass_blur(image,severity=1):
        picture=np.array(image)
        if not (picture.ndim==3 and picture.shape[2]==3 and picture.dtype==np.uint8 and
                11<=picture.shape[0]<=4096 and 11<=picture.shape[1]<=4096 and 1<=severity<=10):
            return original(image,severity=severity)
        sigma,delta,iterations=LEVELS[severity-1]
        shuffled=np.ascontiguousarray(np.uint8(gaussian(picture/255.,sigma=sigma,channel_axis=-1)*255))
        height,width=shuffled.shape[:2]
        offsets=np.random.randint(-delta,delta,size=(iterations,height-2*delta,width-2*delta,2),dtype=np.int64)
        assert kernel(shuffled,offsets,height,width,delta,iterations)==0
        return np.clip(gaussian(shuffled/255.,sigma=sigma,channel_axis=-1),0,1)*255

    return glass_blur
