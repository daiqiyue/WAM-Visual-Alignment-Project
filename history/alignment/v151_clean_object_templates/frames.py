"""Lock original clean frames for a small, independent object-localization comparison."""

import hashlib
import json
from pathlib import Path
import tempfile

import av
from PIL import Image, ImageDraw

from v33.common import ROOT, digest, now, sha, write


BASE = Path(__file__).resolve().parent
PLAN = BASE/'frames.json'
TARGETS = {3: ['moka_pot'], 5: ['alphabet_soup', 'tomato_sauce'], 8: ['black_bowl'], 9: ['black_book']}


def lock():
    assert not PLAN.exists()
    split = ROOT/'dataset_split_v3.json'
    data = json.loads(split.read_text())
    records = []
    for task, objects in TARGETS.items():
        for part in ('train', 'validation'):
            episodes = sorted((e for e in data['episodes'] if e['task_index']==task and e['split']==part),
                              key=lambda e:digest(['v151_original_clean',e['episode_index']]))[:2]
            for e in episodes:
                source = ROOT/'phase1/assets'/data['repo_id']/f"videos/chunk-000/observation.images.image/episode_{e['episode_index']:06d}.mp4"
                target = {int((e['length']-1)*f):phase for f,phase in ((.15,'earlier'),(.65,'later'))}
                with av.open(str(source)) as video:
                    for i,frame in enumerate(video.decode(video=0)):
                        if i in target:
                            rgb=frame.to_ndarray(format='rgb24')
                            assert rgb.shape==(256,256,3)
                            records.append(dict(id=f"e{e['episode_index']}_f{i}", episode=e['episode_index'], frame=i,
                                task=task, split=part, phase=target[i], targets=objects, length=e['length'],
                                source=str(source.relative_to(ROOT)), rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                                video_sha256=sha(source)))
    assert len(records)==32 and len({r['episode'] for r in records})==16
    assert not ({r['episode'] for r in records if r['split']=='train'} & {r['episode'] for r in records if r['split']=='validation'})
    p=dict(utc=now(), split_sha256=sha(split), smoke_scope='four fixed tasks and original external RGB frames only',
           records=records, validation_used_for_template_fit=False, Plus_or_rerendered_images=False)
    p['identity_sha256']=digest(p)
    write(PLAN,p)


def checked():
    p=json.loads(PLAN.read_text())
    assert p['identity_sha256']==digest({k:v for k,v in p.items() if k!='identity_sha256'})
    assert sha(ROOT/'dataset_split_v3.json')==p['split_sha256']
    return p


def original_rgbs(records):
    videos={r['source'] for r in records}
    result={}
    for path in videos:
        local=ROOT/path
        chosen={r['frame']:r for r in records if r['source']==path}
        assert {sha(local)}=={r['video_sha256'] for r in chosen.values()}
        with av.open(str(local)) as video:
            for frame, image in enumerate(video.decode(video=0)):
                if frame not in chosen:
                    continue
                row=chosen[frame]
                data=image.to_ndarray(format='rgb24')
                assert hashlib.sha256(data.tobytes()).hexdigest()==row['rgb_sha256']
                result[row['id']]=data
    assert len(result)==len(records)
    return result


def sheets():
    p=checked()
    rgbs=original_rgbs(p['records'])
    folder=Path(tempfile.mkdtemp(prefix='researcher_v151_annotations_'))
    for task in TARGETS:
        for part in ('train','validation'):
            rows=[r for r in p['records'] if r['task']==task and r['split']==part]
            result=Image.new('RGB',(2*292,2*294),'white')
            draw=ImageDraw.Draw(result)
            for slot,row in enumerate(rows):
                x,y=28+slot%2*292,27+slot//2*294
                result.paste(Image.fromarray(rgbs[row['id']]),(x,y))
                draw.text((x,y-25),f"{row['id']}  {row['phase']}  {part}",fill='#202020')
                for t in range(0,256,32):
                    draw.text((x+t,y-12),str(t),fill='#202020')
                    draw.text((x-27,y+t),str(t),fill='#202020')
                    for u in range(32,256,32):
                        draw.line((x+t-2,y+u,x+t+2,y+u),fill='#a18887',width=1)
                        draw.line((x+t,y+u-2,x+t,y+u+2),fill='#a18887',width=1)
            result.save(folder/f't{task}_{part}.png')
    print(folder)


if __name__=='__main__':
    lock()
    sheets()
