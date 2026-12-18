"""Hash complete tensor/optimizer/RNG state without saving probe checkpoints."""

import hashlib
import struct
import numpy as np
import torch


def digest_state(value):
    h=hashlib.sha256()
    def add(x):
        if isinstance(x,torch.Tensor):
            y=x.detach().cpu().contiguous()
            h.update(b'T'+str(y.dtype).encode()+repr(tuple(y.shape)).encode())
            h.update(y.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x,np.ndarray):
            h.update(b'A'+x.dtype.str.encode()+repr(x.shape).encode()+x.tobytes())
        elif isinstance(x,dict):
            h.update(b'D')
            for k in sorted(x,key=lambda y:(type(y).__name__,repr(y))):add(k);add(x[k])
        elif isinstance(x,(tuple,list)):
            h.update(b'P' if isinstance(x,tuple) else b'L')
            for item in x:add(item)
        elif x is None:h.update(b'N')
        elif isinstance(x,bool):h.update(b'B1' if x else b'B0')
        elif isinstance(x,int):h.update(b'I'+str(x).encode()+b';')
        elif isinstance(x,float):h.update(b'F'+struct.pack('!d',x))
        elif isinstance(x,str):h.update(b'S'+str(len(x.encode())).encode()+b':'+x.encode())
        else:raise TypeError(type(x))
    add(value)
    return h.hexdigest()
