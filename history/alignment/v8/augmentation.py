"""Fixed geometric correspondence; current RGB only, local RNG only."""
from dataclasses import replace
import numpy as np

def augment_current(current, seed):
    rng=np.random.default_rng(seed)
    metadata=[]
    def image(rgb):
        assert rgb.ndim==3 and rgb.shape[-1]==3 and rgb.dtype==np.uint8
        gain=float(rng.uniform(.7,1.3));contrast=float(rng.uniform(.7,1.3))
        channels=rng.uniform(.85,1.15,size=(1,1,3))
        sigma=float(rng.uniform(0,.05))
        x=rgb.astype(np.float32)/255
        x=((x-.5)*contrast+.5)*gain*channels
        x+=rng.normal(0,sigma,size=x.shape)
        result=np.clip(np.rint(x*255),0,255).astype(np.uint8)
        metadata.append(dict(gain=gain,contrast=contrast,channel_gain=channels.ravel().tolist(),noise_sigma=sigma))
        return result
    result=replace(current,image=image(current.image),wrist_image=image(current.wrist_image))
    return result,dict(seed=seed,cameras=metadata,geometric_transform='identity',
                       uses_future=False,proprio_unchanged=True,instruction_unchanged=True)
