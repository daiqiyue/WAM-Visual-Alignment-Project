"""Gzip transport around the existing strict FP32 optimizer checkpoint format.

No tensor casting, optimizer change, or old-file rewrite is performed. Raw
serialization stays in RAM, avoiding an additional uncompressed Shared file.
"""
import gzip
import hashlib
import io
import shutil
from pathlib import Path


def stream_sha(stream):
    stream.seek(0)
    h=hashlib.sha256()
    for block in iter(lambda:stream.read(8<<20),b''):
        h.update(block)
    stream.seek(0)
    return h.hexdigest()


def compress(raw, destination):
    raw.seek(0)
    with gzip.GzipFile(filename='',mode='wb',fileobj=destination,compresslevel=3,mtime=0) as target:
        shutil.copyfileobj(raw,target,length=8<<20)


def decompress(source):
    raw=io.BytesIO()
    with gzip.GzipFile(mode='rb',fileobj=source) as stream:
        shutil.copyfileobj(stream,raw,length=8<<20)
    raw.seek(0)
    return raw


def save(path,runtime,opt,step,coverage,p,include_optimizer=True):
    import torch
    from v84_head_fit.checkpoint import payload
    from v33.common import sha
    path=Path(path)
    assert str(path).endswith('.pt.gz') and not path.exists()
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.partial');assert not temp.exists()
    state=payload(runtime,opt,step,coverage,p,include_optimizer=include_optimizer)
    state['role']='clean-only full-data policy checkpoint; lossless gzip storage'
    raw=io.BytesIO();torch.save(state,raw)
    raw_bytes=raw.getbuffer().nbytes;raw_sha256=stream_sha(raw)
    with temp.open('wb') as destination:compress(raw,destination)
    temp.replace(path)
    return dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path),
        format='gzip_of_original_torch_serialization',uncompressed_bytes=raw_bytes,
        uncompressed_sha256=raw_sha256,exact_training_resume_available=include_optimizer,
        tensor_or_optimizer_precision_changed=False)


def load(receipt,runtime,p,opt=None):
    from v33.common import sha
    from v84_head_fit.checkpoint import load as strict_load
    assert receipt['format']=='gzip_of_original_torch_serialization'
    path=Path(receipt['path'])
    assert path.stat().st_size==receipt['bytes'] and sha(path)==receipt['sha256']
    with path.open('rb') as source:raw=decompress(source)
    assert raw.getbuffer().nbytes==receipt['uncompressed_bytes']
    assert stream_sha(raw)==receipt['uncompressed_sha256']
    return strict_load(raw,runtime,p,opt)
