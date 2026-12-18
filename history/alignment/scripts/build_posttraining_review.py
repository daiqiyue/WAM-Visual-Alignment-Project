"""CPU assembly of matched-noise real model samples, with recorded RGB reference."""
import json
from pathlib import Path
import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'alignment'))
from src.data import LiberoWindows


def main():
    out=ROOT/'alignment/outputs/posttraining_future_review'
    status=json.loads((out/'status.json').read_text());assert status['status']=='completed'
    data=LiberoWindows('train');panels=[];manifest=[]
    for index in status['cases']:
        item=data.get(index)
        with np.load(ROOT/f'alignment/outputs/svam_targets/case{index:03d}/rgb.npz') as f:c0=f['generated']
        videos={'C0 video base / S-VAM video frozen':c0}
        labels={'continued_baseline':'Continued training, selected seed0','robustwam_cosmos':'Robust-WAM, selected seed0','agra_cosmos':'AGRA, selected seed0'}
        for mode,label in labels.items():
            with np.load(out/mode/f'case{index:03d}.npz') as f:videos[label]=f['generated']
        coordinates=[(0,30),(448,30),(0,276),(448,276)]
        case_frames=[]
        for t in range(1,5):
            frame=Image.new('RGB',(896,768),'white');draw=ImageDraw.Draw(frame)
            draw.text((8,7),f"Dataset task{item['task_index']}, future+{t/10:.1f}s | same noise | playback5x slower | two cameras per panel",fill='black')
            for (label,rgb),(x,y) in zip(videos.items(),coordinates):
                draw.text((x+8,y+3),label,fill='black');frame.paste(Image.fromarray(rgb[t]),(x,y+22))
            draw.text((232,525),'Recorded demonstration: review reference only',fill='black')
            frame.paste(Image.fromarray(item['future_rgb'][t-1]),(224,544))
            case_frames.append(np.asarray(frame))
        dest=out/f"task{item['task_index']:02d}_all_models_slow.mp4"
        with imageio.get_writer(dest,fps=2,codec='libx264',quality=8,macro_block_size=1,ffmpeg_params=['-threads','1']) as writer:
            for frame in case_frames:writer.append_data(frame)
        panels.extend(case_frames);manifest.append({'sample_index':index,'sample_key':item['key'],'instruction':item['current'].instruction,'video':str(dest),'GT_used_for_generation':False})
    dest=out/'three_tasks_all_models_slow.mp4'
    with imageio.get_writer(dest,fps=2,codec='libx264',quality=8,macro_block_size=1,ffmpeg_params=['-threads','1']) as writer:
        for frame in panels:writer.append_data(frame)
    (out/'review_manifest.json').write_text(json.dumps({'kind':'actual20-step samples from immutable selected seed0 checkpoints','combined_video':str(dest),
        'same_cases_and_noise_as_original_C0':True,'S_VAM_note':'video backbone frozen at C0; no separate modified-video claim','nominal_horizon_seconds':.4,'playback_slowdown':5,'cases':manifest},indent=2)+'\n')
    print(dest)


if __name__=='__main__':main()
