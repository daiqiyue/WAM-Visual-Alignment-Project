"""CPU-only, five-times-slower previews of genuine saved C0 predictions."""
import json
from pathlib import Path
import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'alignment'))
from src.data import LiberoWindows


def main():
    out=ROOT/'alignment/outputs/future_review';out.mkdir(parents=True,exist_ok=True)
    data=LiberoWindows('train');chosen=[20,24,28];summary=[];rows=[]
    for index in chosen:
        source=ROOT/f'alignment/outputs/svam_targets/case{index:03d}'
        meta=json.loads((source/'metadata.json').read_text())
        with np.load(source/'rgb.npz') as f:generated=f['generated']
        item=data.get(index);assert item['key']==meta['sample_key']
        frames=[]
        for j,(prediction,reference) in enumerate(zip(generated[1:],item['future_rgb'])):
            panel=Image.new('RGB',(896,260),'white');draw=ImageDraw.Draw(panel)
            draw.text((8,4),f"C0 future prediction | nominal +{(j+1)/10:.1f}s",fill='black')
            draw.text((456,4),'Recorded demonstration (comparison only)',fill='black')
            draw.text((8,20),f"Dataset task {item['task_index']}, frame {item['current_index']} | playback 5x slower",fill='black')
            panel.paste(Image.fromarray(prediction),(0,36));panel.paste(Image.fromarray(reference),(448,36))
            frames.append(np.asarray(panel))
        dest=out/f'task{item["task_index"]:02d}_slow_comparison.mp4'
        with imageio.get_writer(dest,fps=2,codec='libx264',quality=8,macro_block_size=1,ffmpeg_params=['-threads','1']) as writer:
            for frame in frames:writer.append_data(frame)
        summary.extend(frames)
        rows.append({'task_index':item['task_index'],'instruction':item['current'].instruction,'sample':item['key'],'source':str(source),'comparison':str(dest),'native_future_offsets':[2,4,6,8],'native_fps':10,'review_playback_fps':2,'GT_used_for_generation':False})
    with imageio.get_writer(out/'three_tasks_slow_comparison.mp4',fps=2,codec='libx264',quality=8,macro_block_size=1,ffmpeg_params=['-threads','1']) as writer:
        for frame in summary:writer.append_data(frame)
    (out/'manifest.json').write_text(json.dumps({'kind':'actual saved C0 model predictions, not image-generator mockups','note':'Nominal future span 0.4s after no-op removal; playback slowed fivefold. Each half contains external+wrist cameras. Raw RGB remains in source NPZ.','cases':rows},indent=2)+'\n')
    print(out/'three_tasks_slow_comparison.mp4')


if __name__=='__main__':main()
