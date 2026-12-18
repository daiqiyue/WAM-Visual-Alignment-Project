"""Validate native LIBERO-Plus RGB and RNG on pinned input frames."""

import ast
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import time

import numpy as np
from PIL import Image
from skimage.filters import gaussian

from v33.common import ROOT, now, sha, write

from .exact_glass import build_fast, same_rng


BASE = Path(__file__).resolve().parent
VENDOR = ROOT/'alignment/vendor/LIBERO-plus/libero/libero/envs/env_wrapper.py'
FIXTURES = ROOT/'alignment/v121_adapter_interpolation/evaluation/manifest.json'


def read(path):
    return json.loads(Path(path).read_text())


def original():
    code=ast.parse(VENDOR.read_text(),str(VENDOR))
    function,=[node for node in code.body if isinstance(node,ast.FunctionDef) and node.name=='glass_blur']
    scope=dict(np=np,gaussian=gaussian)
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(VENDOR),'exec'),scope)
    return scope['glass_blur']


def artifact(out):
    so=out/'libglass_replay.so'
    cc=subprocess.run(['cc','-O3','-fPIC','-shared','-nostdlib','-ffreestanding','-Wall','-Wextra','-Werror','-o',str(so),
                       str(BASE/'glass_replay.c')],capture_output=True,text=True)
    assert cc.returncode==0 and so.is_file(),cc.stderr
    return so


def check_frame(before,after,name,rgb,severity,seed):
    assert rgb.dtype==np.uint8 and rgb.ndim==3 and rgb.shape[-1]==3
    np.random.seed(seed)
    start=time.perf_counter()
    left=before(Image.fromarray(rgb),severity)
    t_old=time.perf_counter()-start
    original_rng=np.random.get_state()
    np.random.seed(seed)
    start=time.perf_counter()
    right=after(Image.fromarray(rgb),severity)
    t_new=time.perf_counter()-start
    assert left.shape==right.shape==rgb.shape and left.dtype==right.dtype
    assert left.tobytes()==right.tobytes(), (name,severity,seed,float(np.abs(left-right).max()))
    assert same_rng(original_rng,np.random.get_state()),(name,severity,seed)
    return dict(frame=name,shape=list(rgb.shape),severity=severity,seed=seed,
                original_seconds=t_old,replay_seconds=t_new,byte_exact=True,rng_exact=True)


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    job=os.environ['SLURM_JOB_ID']
    step=os.environ.get('SLURM_STEP_ID','batch')
    out=BASE/f'CPU_{job}_{step}'
    out.mkdir()
    so=artifact(out)
    before=original()
    after=build_fast(so,before)
    fixed=read(FIXTURES)['fixtures']
    frames={}
    for name,record in fixed.items():
        path=Path(record['path'])
        assert sha(path)==record['sha256']
        with np.load(path,allow_pickle=False) as data:
            for camera in ('image','wrist_image'):
                frames[name+'_'+camera]=data[camera].copy()
    assert len(frames)==8
    rows=[]
    for name,image in frames.items():
        for severity in (1,3,5,8,10):
            rows.append(check_frame(before,after,name,image,severity,7+len(rows)))
    synthetic=np.random.default_rng(125).integers(0,256,size=(37,51,3),dtype=np.uint8)
    for level in range(1,11):
        rows.append(check_frame(before,after,'rectangular_random',synthetic,level,125+level))
    affected=[r for r in rows if r['severity']==8 and r['frame']!='rectangular_random']
    evidence=dict(utc=now(),status='cpu_vendor_glass_rgb_and_rng_exact',CPU_job=job,CPU_step=step,
                  vendor_path=str(VENDOR),vendor_sha256=sha(VENDOR),fixture_manifest_sha256=sha(FIXTURES),
                  sources={name:sha(BASE/name) for name in ('glass_replay.c','exact_glass.py','verify_cpu.py')},
                  library=str(so),library_sha256=sha(so),frames=len(rows),rows=rows,
                  level8_original_seconds=median(r['original_seconds'] for r in affected),
                  level8_replay_seconds=median(r['replay_seconds'] for r in affected),new_scored_rollouts=0)
    write(out/'completed.json',evidence)
    write(BASE/'cpu_verified.json',dict(path=str(out/'completed.json'),sha256=sha(out/'completed.json'),
                                       status=evidence['status'],CPU_job=job,CPU_step=step))
    print({k:evidence[k] for k in ('frames','level8_original_seconds','level8_replay_seconds')},flush=True)


if __name__=='__main__':
    main()
