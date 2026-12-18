"""Label and repeat short native predictions for viewing; never extend model horizon."""
import json
from pathlib import Path
import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
cases={c['case_id']:c for c in map(json.loads,(ROOT/'cases.jsonl').read_text().splitlines())}
for meta_file in sorted((ROOT/'outputs').glob('*/*/task*/metadata.json')):
    meta=json.loads(meta_file.read_text())
    if meta['status']!='completed':continue
    directory=meta_file.parent
    prediction=np.load(directory/'raw_prediction.npz')['frames']
    case=cases[meta['case_id']]
    ref=np.load(ROOT/case['reference']['artifact'])
    indices=np.round(np.asarray(meta['frame_time_s'])*20).astype(int)
    reference=np.concatenate([ref['image'][indices],ref['wrist_image'][indices]],axis=2)
    fps=1/(meta['frame_time_s'][1]-meta['frame_time_s'][0])
    target=directory/'watch_comparison.mp4'
    with imageio.get_writer(str(target),fps=fps,codec='libx264',quality=8,macro_block_size=1) as writer:
        for repeat in range(4):
            for i in range(len(prediction)):
                canvas=Image.new('RGB',(896,288),'#f7f7f7')
                draw=ImageDraw.Draw(canvas)
                draw.text((8,5),f"{meta['model']} / {case['case_id']} | horizon {max(meta['frame_time_s']):.1f}s | replay {repeat+1}/4",fill='black')
                draw.text((8,21),case['instruction'],fill='black')
                draw.text((8,43),f"MODEL prediction  t=+{meta['frame_time_s'][i]:.2f}s" + (' (condition)' if i==0 else ''),fill='#8c2929')
                draw.text((456,43),'RECORDED demonstration reference',fill='#21538a')
                for offset,frame in [(0,prediction[i]),(448,reference[i])]:
                    canvas.paste(Image.fromarray(frame).resize((448,224),Image.Resampling.BILINEAR),(offset,64))
                writer.append_data(np.asarray(canvas))
    print(target,flush=True)
