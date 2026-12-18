"""Select independent clean tracks without checking their visual content or outcomes."""

import hashlib
import json
from pathlib import Path
import tempfile

import av
from PIL import Image, ImageDraw

from v33.common import ROOT, digest, now, sha, write
from v151_clean_object_templates.frames import PLAN as PREVIOUS, TARGETS


BASE = Path(__file__).resolve().parent
PLAN = BASE/'tracks.json'
SPLIT = ROOT/'dataset_split_v3.json'


def lock_and_render():
    assert not PLAN.exists()
    split = json.loads(SPLIT.read_text())
    previous = json.loads(PREVIOUS.read_text())
    excluded = {r['episode'] for r in previous['records']}
    folder=Path(tempfile.mkdtemp(prefix='researcher_v152_clean_'))
    rows=[]
    for task, targets in TARGETS.items():
        episodes=sorted((r for r in split['episodes'] if r['task_index']==task and r['split']=='validation'
                         and r['episode_index'] not in excluded),key=lambda r:digest(['v152_independent',r['episode_index']]))[:3]
        assert len(episodes)==3
        sheet=Image.new('RGB',(3*292,294),'white')
        draw=ImageDraw.Draw(sheet)
        for slot,row in enumerate(episodes):
            episode=row['episode_index']
            early,late=[int((row['length']-1)*f) for f in (.15,.65)]
            frames=[*range(early,late,5),late]
            path=ROOT/'phase1/assets'/split['repo_id']/f'videos/chunk-000/observation.images.image/episode_{episode:06d}.mp4'
            hashes={}
            with av.open(str(path)) as video:
                for index,frame in enumerate(video.decode(video=0)):
                    if index not in frames:
                        continue
                    data=frame.to_ndarray(format='rgb24')
                    hashes[str(index)]=hashlib.sha256(data.tobytes()).hexdigest()
                    if index==late:
                        x,y=28+slot*292,27
                        sheet.paste(Image.fromarray(data),(x,y))
                        draw.text((x,y-25),f'e{episode}_f{late}',fill='#202020')
                        for t in range(0,256,32):
                            draw.text((x+t,y-12),str(t),fill='#202020')
                            draw.text((x-27,y+t),str(t),fill='#202020')
                            for u in range(32,256,32):
                                draw.line((x+t-2,y+u,x+t+2,y+u),fill='#a18887',width=1)
                                draw.line((x+t,y+u-2,x+t,y+u+2),fill='#a18887',width=1)
            assert len(hashes)==len(frames)
            rows.append(dict(id=f'e{episode}_f{late}',episode=episode,task=task,split='validation',targets=targets,
                             early=early,late=late,frames=frames,frame_sha256=hashes,
                             video=str(path.relative_to(ROOT)),video_sha256=sha(path)))
        sheet.save(folder/f't{task}.png')
    assert len({r['episode'] for r in rows})==12 and not excluded & {r['episode'] for r in rows}
    data=dict(utc=now(),rows=rows,split_sha256=sha(SPLIT),prior_frames_sha256=sha(PREVIOUS),
              sampling='fixed three unseen-to-v151 validation episodes per task; original 15–65% at every fifth source frame',
              no_model_score_based_selection=True)
    data['identity_sha256']=digest(data)
    write(PLAN,data)
    print(folder,flush=True)


if __name__=='__main__':
    lock_and_render()
