"""Read seven current action scalars from an owned stopped-in-render process.

Read-only debugging for the recorded NumPy1.26 / CPython64 ABI. Refuses other
users, nonfloating dtypes or shapes other than a seven-dimensional action.
"""
import argparse
import json
import math
import os
from pathlib import Path
import struct


def main():
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True);p.add_argument('--address',type=int,required=True);p.add_argument('--output',required=True);args=p.parse_args()
    proc=Path('/proc')/str(args.pid);assert proc.stat().st_uid==os.getuid()
    with (proc/'mem').open('rb',buffering=0) as mem:
        def read(address,size):mem.seek(address);data=mem.read(size);assert len(data)==size;return data
        header=read(args.address,72)
        data_address=struct.unpack_from('Q',header,16)[0];ndim=struct.unpack_from('i',header,24)[0]
        dims=struct.unpack_from('Q',header,32)[0];descriptor=struct.unpack_from('Q',header,56)[0]
        assert ndim==1 and struct.unpack('q',read(dims,8))[0]==7
        dtype=read(descriptor,40);assert dtype[24:25]==b'f'
        size=struct.unpack_from('i',dtype,32)[0];assert size in [4,8]
        values=struct.unpack('<7'+('f' if size==4 else 'd'),read(data_address,size*7))
    result={'pid':args.pid,'shape':[7],'element_bytes':size,'physical_action':values,
            'all_finite':all(math.isfinite(v) for v in values),'read_only':True,
            'source':'NumPy array address from recorded py-spy rollout-frame local; no model mutation'}
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
