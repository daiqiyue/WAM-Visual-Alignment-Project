"""Small train-only self-generated target pilot; never persist Cosmos hidden states."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'alignment'))
sys.path.insert(0, str(ROOT/'phase1/scripts'))
from src.data import LiberoWindows
from src.runtime import CosmosRuntime
from src.teachers import SVAMTeachers
from run_diagnostic import mp4


def write(path, value):path.write_text(json.dumps(value, indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cases', type=int, default=2)
    parser.add_argument('--teachers-only',action='store_true')
    parser.add_argument('--coverage',action='store_true',help='40 fixed cases: ten tasks, three training times plus ten episode-disjoint regression holdouts')
    args=parser.parse_args()
    indices=list(range(30))+list(range(40,50)) if args.coverage else list(range(args.cases))
    out=ROOT/'alignment/outputs/svam_targets';out.mkdir(parents=True, exist_ok=True)
    status={'status':'running','job_id':os.environ.get('SLURM_JOB_ID'),'cases_requested':len(indices),'sample_indices':indices,'generated':0,'teacher_extracted':0,'exceptions':[]}
    write(out/'status.json', status)
    try:
        data=LiberoWindows('train');torch.manual_seed(0);torch.cuda.manual_seed_all(0)
        plan={'sample_indices':indices,'distillation_train_indices':[i for i in indices if not 10<=i<20],
              'regression_holdout_indices':[i for i in indices if 10<=i<20],
              'selection':'fixed before generation; no quality filtering; all from action-training split',
              'regression_holdout_scope':'different episodes from decoupler training; not action validation',
              'data_identity':data.manifest['identity_sha256'],
              'C0':json.loads((ROOT/'alignment/configs/C0.json').read_text())['identity_sha256']}
        write(out/'cache_plan.json',plan)
        runtime=None if args.teachers_only else CosmosRuntime(out/'runtime', 'frozen_video_baseline')
        for i in ([] if args.teachers_only else indices):
            window=data.get(i);assert window['split']=='train'
            dest=out/f'case{i:03d}';dest.mkdir(exist_ok=True)
            if (dest/'rgb.npz').exists() and (dest/'metadata.json').exists():
                old=json.loads((dest/'metadata.json').read_text())
                assert old['C0']==runtime.c0['identity_sha256'] and old['data_identity']==data.manifest['identity_sha256']
                assert old['sample_key']==window['key'] and old['seed']==1000+i and old['steps']==20
                assert old['one_vs_full_first_feature_max_abs']==0
                status['generated']+=1;write(out/'status.json',status)
                continue
            torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
            first, video, meta=runtime.sample_future_video(window['current'], 1000+i, 20)
            one, mapping=runtime.action_conditioning_pass(window['current'], 1000+i)
            error=float((first-one[17]).abs().max())
            assert error==0, f'Student first pass differs from full trajectory: {error}'
            torch.cuda.synchronize()
            rgb=(video[0].permute(0,2,3,1).float().clamp(0,1)*255).byte().cpu().numpy()
            assert rgb.shape==(5,224,448,3)
            current=runtime.adapter.image(window['current'])[None]
            meta.update({'sample_key':window['key'],'sample_index':i,'episode_index':window['episode_index'],
                         'split':'train','data_identity':data.manifest['identity_sha256'],
                         'source':'C0 self-generated video; no GT future teacher targets',
                         'mapping':mapping,'one_vs_full_first_feature_max_abs':error,
                         'first_feature_sha256':hashlib.sha256(first.float().cpu().numpy().tobytes()).hexdigest(),
                         'generation_seconds':time.perf_counter()-start,
                         'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                         'instruction':window['current'].instruction})
            np.savez_compressed(dest/'rgb.npz', generated=rgb, current=current)
            mp4(dest/'generated_future.mp4',rgb[1:],10)
            # GT is used only in this diagnostic comparison, after generation ends.
            ref=np.concatenate([current,window['future_rgb']],axis=0)
            mp4(dest/'comparison.mp4',[np.concatenate([a,b],axis=1) for a,b in zip(rgb[1:],ref[1:])],10)
            sheet=Image.new('RGB',(5*448,2*248),'white');draw=ImageDraw.Draw(sheet)
            for j in range(5):
                sheet.paste(Image.fromarray(rgb[j]),(j*448,24));sheet.paste(Image.fromarray(ref[j]),(j*448,272))
                draw.text((j*448+4,4),f'generated +{j/10:.1f}s',fill='black')
                draw.text((j*448+4,252),'recorded reference (review only)',fill='black')
            sheet.save(dest/'contact_sheet.png');write(dest/'metadata.json',meta)
            del first, one, video
            status['generated']+=1;write(out/'status.json',status)
            print('Generated',window['key'],flush=True)
        del runtime;gc.collect();torch.cuda.empty_cache()
        teachers=SVAMTeachers(out)
        for i in indices:
            dest=out/f'case{i:03d}';meta=json.loads((dest/'metadata.json').read_text())
            with np.load(dest/'rgb.npz') as f:generated=f['generated'];current=f['current']
            expected=data.get(i)
            c0=json.loads((ROOT/'alignment/configs/C0.json').read_text())
            assert meta['C0']==c0['identity_sha256'] and meta['data_identity']==data.manifest['identity_sha256']
            assert meta['sample_key']==expected['key'] and meta['seed']==1000+i and meta['steps']==20
            assert meta['one_vs_full_first_feature_max_abs']==0 and meta['split']=='train'
            if args.teachers_only:status['generated']+=1
            if (dest/'targets.pt').exists():
                old=torch.load(dest/'targets.pt',map_location='cpu',weights_only=False)
                assert old['metadata']['C0']==meta['C0'] and old['metadata']['data_identity']==meta['data_identity']
                assert old['generated_rgb_sha256']==hashlib.sha256(generated.tobytes()).hexdigest()
                assert old['current_rgb_sha256']==hashlib.sha256(current.tobytes()).hexdigest()
                assert old['teacher_source_sha256']==hashlib.sha256((ROOT/'alignment/src/teachers.py').read_bytes()).hexdigest()
                status['teacher_extracted']+=1;write(out/'status.json',status)
                continue
            torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
            targets=teachers.extract(generated);reference=teachers.extract(current)
            torch.cuda.synchronize()
            payload={'targets':targets,'reference':reference,'metadata':meta,
                     'teacher_identity':json.loads((ROOT/'alignment/teacher_asset_manifest.json').read_text()),
                     'target_source':'generated_video','reference_source':'current_observation',
                     'axes':['rgb_time','camera','row_major_patch','channel']}
            payload['generated_rgb_sha256']=hashlib.sha256(generated.tobytes()).hexdigest()
            payload['current_rgb_sha256']=hashlib.sha256(current.tobytes()).hexdigest()
            payload['teacher_source_sha256']=hashlib.sha256((ROOT/'alignment/src/teachers.py').read_bytes()).hexdigest()
            temp=dest/'targets.partial';torch.save(payload,temp);temp.replace(dest/'targets.pt')
            meta['teacher_seconds']=time.perf_counter()-start
            meta['teacher_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
            meta['target_bytes']=(dest/'targets.pt').stat().st_size
            meta['target_shapes']={k:list(v.shape) for k,v in targets.items()}
            meta['reference_shapes']={k:list(v.shape) for k,v in reference.items()}
            write(dest/'metadata.json',meta)
            status['teacher_extracted']+=1;write(out/'status.json',status)
            print('Extracted',i,meta['target_shapes'],meta['target_bytes'],flush=True)
        status['status']='completed'
        status['total_target_bytes']=sum(p.stat().st_size for p in out.glob('case*/targets.pt'))
    except Exception:
        status['status']='failed';status['exceptions'].append(traceback.format_exc());raise
    finally:write(out/'status.json',status)


if __name__=='__main__':main()
