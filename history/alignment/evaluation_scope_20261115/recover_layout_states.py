"""Recover evaluation-only official blobs already present locally; no download or index mutation."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import numpy as np
import torch
from v33.common import ROOT,SHARED,now,sha,write
from v34 import safe_storage

BASE=Path(__file__).resolve().parent
REPO=ROOT/'alignment/vendor/LIBERO-plus'
PREFIX='libero/libero/init_files/libero_newobj/libero_10/'
DEST=SHARED/'assets/cosmos_visual_alignment/evaluation_scope_20261115/libero_newobj'
COMMIT='4976dc30028e805ff8094b55501d532c48fec182'


def main():
    torch.set_num_threads(1)
    assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()==COMMIT
    inventory=json.loads((BASE/'audit.json').read_text());expected=set(inventory['missing_unique_files'])
    assert len(expected)==312 and all('/init_files/libero_newobj/libero_10/' in p for p in expected)
    raw=subprocess.check_output(['git','-C',str(REPO),'ls-tree','-r','-l',COMMIT,PREFIX],text=True)
    blobs={}
    for line in raw.splitlines():
        info,path=line.split('\t');mode,kind,object_id,size=info.split()
        assert mode=='100644' and kind=='blob' and path.startswith(PREFIX)
        if str(REPO/path) in expected:blobs[path]=(object_id,int(size))
    assert len(blobs)==312
    safe_storage.BASE=BASE;capacity=safe_storage.storage_check(sum(size for _,size in blobs.values())+5_000_000)
    link=REPO/'libero/libero/init_files/libero_newobj'
    assert not link.exists() and not link.is_symlink(), 'Refuse overwrite an existing repository path'
    assert not DEST.exists(), 'Preserve previous asset recovery before any retry'
    (DEST/'libero_10').mkdir(parents=True)
    records=[]
    for path,(object_id,size) in sorted(blobs.items()):
        data=subprocess.check_output(['git','-C',str(REPO),'cat-file','blob',object_id])
        assert len(data)==size
        assert hashlib.sha1(b'blob '+str(size).encode()+b'\0'+data).hexdigest()==object_id
        target=DEST/'libero_10'/Path(path).name;assert not target.exists()
        partial=target.with_suffix('.partial');partial.write_bytes(data);partial.replace(target)
        state=torch.load(target,map_location='cpu',weights_only=False)
        array=np.asarray(state);normalized=array.reshape(1,-1)
        assert normalized.size>0 and np.isfinite(normalized).all()
        records.append(dict(repo_path=path,git_object=object_id,bytes=size,sha256=sha(target),
            target=str(target),raw_shape=list(array.shape),official_reshape=list(normalized.shape),numeric_finite=True))
    assert len(records)==312
    link.symlink_to(DEST,target_is_directory=True)
    assert all(Path(p).is_file() for p in expected)
    write(BASE/'layout_state_recovery.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],
        source_commit=COMMIT,source_script_sha256=sha(__file__),source_inventory_sha256=sha(BASE/'audit.json'),
        recovered_files=len(records),payload_bytes=sum(r['bytes'] for r in records),records=records,
        capacity_check=capacity,repository_symlink=str(link),physical_assets_root=str(DEST),
        network_downloads=0,git_index_and_existing_files_unchanged=True,training_use=False,
        model_or_GPU_simulation=False,new_rollouts=0,
        remaining_uncertainty='Finite officialstate vectors only; simulator model/state compatibility, required sceneassets and resets remain untested.'))


if __name__=='__main__':main()
