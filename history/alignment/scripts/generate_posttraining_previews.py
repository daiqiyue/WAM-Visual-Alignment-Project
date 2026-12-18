"""Genuine future samples from locked seed0 video adapters on existing train cases."""
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'alignment'))
from src.data import LiberoWindows
from evaluate_clean import load_policy
from select_checkpoints import read_selection_lock


def main():
    out=ROOT/'alignment/outputs/posttraining_future_review';out.mkdir(exist_ok=True)
    lock_path=ROOT/'alignment/checkpoint_selection.json';lock=read_selection_lock(lock_path)
    status={'status':'running','job_id':os.environ['SLURM_JOB_ID'],'selection_identity':lock['identity_sha256'],'cases':[20,24,28],
            'scope':'same predeclared training cases as original preview; no OOD, no quality-based filtering, no training or selection updates','generated':[]}
    torch.set_num_threads(8);data=LiberoWindows('train')
    try:
        for mode in ['continued_baseline','robustwam_cosmos','agra_cosmos']:
            dest=out/mode;dest.mkdir(exist_ok=True);start=time.perf_counter()
            policy=load_policy(mode,dest,seed=0,selection_lock=lock_path)
            checkpoint=next(r for r in lock['selected'] if r['mode']==mode and r['seed']==0)
            for index in status['cases']:
                item=data.get(index);seed=1000+index;torch.cuda.synchronize();sample_start=time.perf_counter()
                first,video,meta=policy.runtime.sample_future_video(item['current'],seed,20)
                torch.cuda.synchronize()
                rgb=(video[0].permute(0,2,3,1).float().clamp(0,1)*255).byte().cpu().numpy();assert rgb.shape==(5,224,448,3)
                original=json.loads((ROOT/f'alignment/outputs/svam_targets/case{index:03d}/metadata.json').read_text())
                assert meta['initial_noise_sha256']==original['initial_noise_sha256'] and item['key']==original['sample_key']
                np.savez_compressed(dest/f'case{index:03d}.npz',generated=rgb)
                meta.update(mode=mode,training_seed=0,selected_checkpoint=checkpoint['label'],checkpoint_sha256=checkpoint['checkpoint_sha256'],
                            sample_key=item['key'],sample_index=index,generation_seconds=time.perf_counter()-sample_start,GT_future_used_for_generation=False,
                            same_initial_noise_as_C0_preview=True)
                (dest/f'case{index:03d}.json').write_text(json.dumps(meta,indent=2)+'\n');status['generated'].append(meta)
                (out/'status.json').write_text(json.dumps(status,indent=2)+'\n')
                print(json.dumps({'mode':mode,'case':index,'seconds':meta['generation_seconds']}),flush=True)
                del first,video
            print('Model total setup/sample seconds',mode,time.perf_counter()-start,flush=True)
            del policy;gc.collect();torch.cuda.empty_cache()
        status['status']='completed'
    except Exception:
        status['status']='failed';status['exception']=traceback.format_exc();raise
    finally:(out/'status.json').write_text(json.dumps(status,indent=2)+'\n')


if __name__=='__main__':main()
