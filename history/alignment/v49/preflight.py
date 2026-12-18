"""Verify existing assets, all paired inputs, and old reference feature provenance."""
import hashlib
import json
import os
import numpy as np
import torch
from safetensors import safe_open
from .common import ROOT,BASE,plan,now,sha,write
from .teacher import ASSET,pixels
from v34 import safe_storage

def main():
    assert os.environ.get('SLURM_JOB_ID') and not os.environ.get('CUDA_VISIBLE_DEVICES','')
    identity=plan();manifest=json.loads((ROOT/'alignment/dinov3_asset_manifest.json').read_text())
    for row in manifest['assets']:
        assert row['status']=='verified' and row['revision']==identity['teacher_revision']
        path=Path(row['local_path']);assert path.stat().st_size==row['actual_bytes'] and sha(path)==row['actual_sha256']
    config=json.loads((ASSET/'config.json').read_text())
    assert (config['hidden_size'],config['patch_size'],config['num_register_tokens'])==(768,16,4)
    with safe_open(ASSET/'model.safetensors',framework='pt',device='cpu') as f:
        header=dict(tensors=len(f.keys()),shapes={k:list(f.get_slice(k).get_shape()) for k in f.keys()})
    reference=json.loads((ROOT/'alignment/v43/revision_check_v2/result.json').read_text());assert reference['status']=='completed'
    assert reference['unique_RGB_encodings']==350 and sha(reference['measurements'])==reference['measurements_sha256']
    features=Path(reference['measurements']).parent/'features';seen={};first=[]
    for pair in identity['pairs']:
        path=ROOT/pair['npz'];assert sha(path)==pair['sha256']
        with np.load(path,allow_pickle=False) as arrays:
            for a,b in [('clean_states','perturbed_states'),('proprio','perturbed_proprio'),('camera_geometry','perturbed_camera_geometry')]:assert np.array_equal(arrays[a],arrays[b])
            a,b=arrays['clean_rgb'],arrays['perturbed_rgb'];assert a.shape==b.shape==(5,2,256,256,3)
            if not first:first=[a[0,0].copy(),a[0,1].copy()]
            for group in [a,b]:
                for t in range(5):
                    for v in range(2):
                        key=hashlib.sha256(np.ascontiguousarray(group[t,v]).tobytes()).hexdigest()
                        if key in seen:continue
                        file=features/(key+'.pt');payload=torch.load(file,map_location='cpu',weights_only=False)
                        assert payload['RGB_sha256']==key and payload['teacher_identity']==reference['teacher_identity']
                        assert payload['role']=='evaluation only, never a training target cache'
                        assert payload['feature'].shape==(196,768) and torch.isfinite(payload['feature']).all()
                        seen[key]=dict(path=str(file),sha256=sha(file))
    assert len(seen)==350
    x=pixels(first);assert x.shape==(2,3,224,224)
    import cv2
    numpy=np.stack([cv2.resize(rgb,(224,224),interpolation=cv2.INTER_AREA) for rgb in first]).astype(np.float32)/255
    numpy=(numpy-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    error=float((x-torch.from_numpy(numpy).permute(0,3,1,2)).abs().max());assert error<1e-6
    safe_storage.BASE=BASE;used=safe_storage.storage_check(1_000_000_000)
    forecast=json.loads((ROOT/'alignment/storage_forecast_20261116/result.json').read_text())
    assert forecast['forecast_upper_bytes']+1_000_000_000<400_000_000_000
    write(BASE/'preflight_completed.json',dict(status='completed',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],plan_sha256=identity['identity_sha256'],
        teacher_weights_sha256=next(r['actual_sha256'] for r in manifest['assets'] if r['file']=='model.safetensors'),model_header=header,
        unique_reference_features=350,reference_feature_sources=seen,preprocess_max_abs_CPU_difference=error,
        current_storage=used,conservative_fixed_pipeline_forecast_with_probe_bytes=forecast['forecast_upper_bytes']+1_000_000_000,
        new_model_downloads=0,new_training=0,new_GPU_compute=0,new_rollouts=0))
    print(json.dumps(dict(status='completed',unique_features=350,pixel_regression=error)))

from pathlib import Path
if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        write(BASE/'preflight_failure.json',dict(status='failed_preflight_no_policy_impact',utc=now(),error=traceback.format_exc()))
        raise
