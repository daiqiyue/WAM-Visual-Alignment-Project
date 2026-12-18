"""Encode originally downloaded LIBERO camera videos for matched location probes."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from time import monotonic

import numpy as np

from phase_visual_raw import LOCK
from continue_native import HERE, filehash, read, write


def encode(model,images,projection):
    import torch
    from torch.nn import functional as F

    d=projection.device
    tensor=torch.from_numpy(images).to(d).permute(0,3,1,2).float()/255
    tensor=F.interpolate(tensor,(224,224),mode="bilinear",align_corners=False)
    norm=(tensor-tensor.new_tensor([.485,.456,.406])[None,:,None,None])/tensor.new_tensor([.229,.224,.225])[None,:,None,None]
    with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
        raw=model(pixel_values=norm).last_hidden_state
    grid=raw[:,1+model.config.num_register_tokens:].float()
    assert grid.shape[1:]==(16*16,768)
    pooled=F.adaptive_avg_pool2d(grid.transpose(1,2).reshape(-1,768,16,16),(4,4))
    projected=F.layer_norm(pooled.flatten(2).transpose(1,2),(768,))@projection
    return projected.flatten(1).cpu().numpy()


def run(label_job):
    import torch
    from transformers import Dinov2WithRegistersModel
    from v499_authorized_ice_evaluation.dispatch import live_allocation

    allocation=live_allocation()
    start=monotonic()
    lock=read(LOCK)
    teacher=Path(lock["teacher"])
    for p in ("model.safetensors","config.json","preprocessor_config.json"):
        assert filehash(teacher/p)==lock["files"][str(teacher/p)]
    model,keys=Dinov2WithRegistersModel.from_pretrained(
        str(teacher),local_files_only=True,output_loading_info=True
    )
    assert not any(keys.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs"))
    model=model.eval().requires_grad_(False).cuda()
    torch.set_num_threads(4)
    projection=(torch.randn((768,32),generator=torch.Generator().manual_seed(24601))/(32**.5)).cuda()
    out=HERE/f"phase_visual_features_GPU_{allocation['JobId']}"
    out.mkdir()
    sources={}
    clip_count=0
    obs_count=0
    running_records=0
    for task in range(10):
        src=HERE/f"phase_raw_{label_job}_{task}.json"
        raw=read(src)
        assert raw["task"]==task and raw["plus_inputs"]==0 and raw["lock"]==filehash(LOCK)
        sources[str(src)]=filehash(src)
        rows=defaultdict(set)
        for row in raw["rows"]:
            rows[row["episode"]].add(row["frame"])
        task_bank={}
        bank=Path(raw["images"])
        assert filehash(bank)==raw["images_sha256"]
        with np.load(bank,allow_pickle=False) as packed:
            for e,indices in sorted(rows.items()):
                item=lock["cases"][str(e)]
                assert item["task"]==task
                frames=sorted(indices)
                np.testing.assert_array_equal(packed[f"e{e}_frames"],frames)
                images=packed[f"e{e}_images"]
                assert images.shape==(len(frames),2,128,128,3)
                with torch.inference_mode():
                    features=np.concatenate([
                        encode(model,b.reshape(-1,128,128,3),projection)
                        for b in np.array_split(images,1+len(images)//16)])
                assert features.shape==(len(frames)*2,512)
                task_bank[f"e{e}_frames"]=np.array(frames,dtype=np.int32)
                task_bank[f"e{e}_vision"]=features.reshape(len(frames),1024).astype(np.float16)
                obs_count+=len(frames)
                clip_count+=1
        path=out/f"task_{task}.npz"
        np.savez_compressed(path,**task_bank)
        sources[str(path)]=filehash(path)
        running_records+=len(raw["rows"])
        print("FEATURES",task,len(rows),obs_count,round(monotonic()-start,1),flush=True)
    assert clip_count==len(lock["cases"])
    write(out/"verified.json",dict(sources=sources,lock=filehash(LOCK),job=allocation["JobId"],label_job=label_job,
                                  observations=obs_count,episodes=clip_count,training_rows_and_validation_rows=running_records,
                                  seconds=monotonic()-start,plus_inputs=0,protected_cases_read=0))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--labels",type=int,required=True)
    run(p.parse_args().labels)
