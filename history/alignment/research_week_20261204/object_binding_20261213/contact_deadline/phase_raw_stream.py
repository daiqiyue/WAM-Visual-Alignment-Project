"""Retry the exact raw registration without thousands of tiny HTTP requests."""
from argparse import ArgumentParser
from contextlib import contextmanager
from datetime import datetime,timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import sleep
from unittest.mock import patch

import phase_visual_raw as raw
from continue_native import HERE, filehash, read, write

LOCK=HERE/"phase_raw_stream_lock.json"


def after_seconds(value,attempt):
    if not value:
        return 60*(attempt+1)
    if value.isdigit():
        return max(1,int(value))
    deadline=parsedate_to_datetime(value)
    return max(1,(deadline-datetime.now(timezone.utc)).total_seconds())


@contextmanager
def stream_once(url,byte_limit):
    import requests

    byte_limit=max(byte_limit,3*1024**3)
    with TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR","/tmp"),prefix="clean-libero-h5-") as temp:
        path=Path(temp)/"source.hdf5"
        for attempt in range(4):
            delay=None
            with requests.get(url,stream=True, timeout=(20,150),headers={"Accept-Encoding":"identity"}) as reply:
                if reply.status_code in (429,503):
                    delay=after_seconds(reply.headers.get("Retry-After"),attempt)
                    if delay>300 or attempt==3:
                        raise OSError(f"Public download remains rate limited, retry delay {delay} seconds")
                    print("SOURCE WAIT",reply.status_code,delay,flush=True)
                else:
                    assert reply.status_code==200,f"Original HDF5 download status {reply.status_code}"
                    length=reply.headers.get("Content-Length")
                    assert length is None or int(length)<=byte_limit
                    linked=[r.headers.get("x-linked-etag","").strip('"') for r in reply.history]
                    checks=[h for h in linked if re.fullmatch(r"[a-f0-9]{64}",h)]
                    digest=sha256()
                    size=0
                    with path.open("xb") as file:
                        for chunk in reply.iter_content(chunk_size=8*1024**2):
                            size+=len(chunk)
                            assert size<=byte_limit
                            file.write(chunk)
                            digest.update(chunk)
                    assert size>0 and (length is None or size==int(length))
                    assert not checks or all(h==digest.hexdigest() for h in checks)
                    print("SOURCE STAGED",size,digest.hexdigest(),bool(checks),flush=True)
            if delay is None:
                break
            sleep(delay)
        with path.open("rb") as local:
            local.downloaded=size
            yield local


def freeze():
    sources=(Path(__file__).resolve(),HERE/"phase_raw_stream.md",HERE/"phase_raw_stream.sbatch",
             raw.LOCK,HERE/"phase_visual_raw.py",HERE/"phase-visual-raw-7734559.log")
    write(LOCK,dict(sources={str(p):filehash(p) for p in sources},failed_job=7734559,concurrency=2))


def run(task,out):
    from research_week_20261204.scene_visual import validate

    lock=read(LOCK)
    assert all(filehash(p)==h for p,h in lock["sources"].items())
    with patch.object(validate,"RangeFile",stream_once):
        raw.fold(task,out)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--task",type=int)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.freeze:
        freeze()
    else:
        run(a.task,a.out)
