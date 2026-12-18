"""Small clean-only descriptors of photometry and camera texture."""

import numpy as np
from PIL import Image


def descriptors(images):
    blocks = []
    for image in images:
        x = np.asarray(Image.fromarray(image).resize((96,96),Image.Resampling.BOX),dtype=np.float32)/255
        assert x.shape==(96,96,3)
        tiles = x.reshape(4,24,4,24,3).transpose(0,2,1,3,4).reshape(16,-1,3)
        color = np.quantile(tiles,[.25,.5,.75],axis=1).reshape(-1)
        gray = x@np.array([.2126,.7152,.0722],dtype=np.float32)
        lap = abs(4*gray[1:-1,1:-1]-gray[:-2,1:-1]-gray[2:,1:-1]-gray[1:-1,:-2]-gray[1:-1,2:])
        regions = lap[1:-1,1:-1].reshape(4,23,4,23).transpose(0,2,1,3).reshape(16,-1)
        texture = np.quantile(regions,[.25,.5,.75,.9],axis=1).reshape(-1)
        blocks.extend((color,texture))
    assert len(blocks)==4 and all(np.isfinite(x).all() for x in blocks)
    return blocks


def block_distances(value, reference, scale):
    distances = np.sqrt(np.mean(((reference-value)/scale)**2,axis=1))
    assert len(distances)>=3
    return float(np.partition(distances,2)[:3].mean())


def fit_task(matrix):
    blocks = []
    scores = []
    for i,vec in enumerate(matrix):
        median = np.median(vec,axis=0)
        floor = .015 if i%2==0 else .0075
        scale = np.maximum(1.4826*np.median(abs(vec-median),axis=0),floor)
        loo = np.array([block_distances(v,np.delete(vec,j,axis=0),scale) for j,v in enumerate(vec)])
        norm = max(float(np.median(loo)),.05)
        scores.append(loo/norm)
        blocks.append(dict(references=vec.tolist(),scale=scale.tolist(),normalizer=norm))
    return blocks,np.max(scores,axis=0)


def pack(blocks):
    return [(np.asarray(x['references']),np.asarray(x['scale']),x['normalizer']) for x in blocks]


def evaluate(images, params):
    return max(block_distances(v,ref,scale)/norm for v,(ref,scale,norm) in zip(descriptors(images),params,strict=True))
