"""Pinned public encoder weights only; never fetch a duplicate original checkpoint."""
import json,urllib.request,hashlib,os
from pathlib import Path
from .common import BASE,ASSETS,ROOT,now,write,sha
from v34 import safe_storage

def main():
    safe_storage.BASE=BASE
    capacity=safe_storage.storage_check(15_000_000_000)
    metadata=json.loads((ROOT/'alignment/v66_arps/sources/vjepa2_model_metadata.json').read_text())
    revision='b3c1679b7c34d3255ef3547f27c7b226aefab26f'
    assert metadata['sha']==revision
    selected=['model.safetensors','config.json','video_preprocessor_config.json']
    rows=[];folder=ASSETS/'teacher';folder.mkdir(parents=True,exist_ok=True)
    for name in selected:
        entry=next(x for x in metadata['siblings'] if x['rfilename']==name)
        target=folder/name
        expected=entry.get('lfs',{}).get('sha256')
        def verify(path):
            assert path.stat().st_size==entry['size'],name
            if expected:assert sha(path)==expected,name
            else:
                data=path.read_bytes();assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==entry['blobId']
        if target.exists():verify(target);reused=True
        else:
            partial=target.with_suffix(target.suffix+'.partial');assert not partial.exists(),('preserve/reconcile incomplete download',partial)
            url=f'https://huggingface.co/facebook/vjepa2-vitl-fpc64-256/resolve/{revision}/{name}'
            with urllib.request.urlopen(url,timeout=90) as response,partial.open('xb') as stream:
                count=0
                while chunk:=response.read(8*1024*1024):
                    stream.write(chunk);count+=len(chunk)
                    if name=='model.safetensors' and count//(128*1024*1024)!=(count-len(chunk))//(128*1024*1024):print('download bytes',count,flush=True)
            verify(partial);partial.replace(target);reused=False
        rows.append(dict(name=name,bytes=target.stat().st_size,sha256=sha(target),reused=reused))
    write(BASE/'teacher_assets_completed.json',dict(status='completed',utc=now(),CPU_job=os.environ.get('SLURM_JOB_ID'),revision=revision,files=rows,capacity=capacity))
    print('Pinned public VJEPA2 safetensors/config verified; no original/model.pth download',flush=True)
if __name__=='__main__':main()
