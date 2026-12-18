"""Check whether clean-calibrated directional detail reconstruction can undo sensor blur."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np

from v33.common import digest, sha, write
from v482_motion_compensated_sensor import study as archive


ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'plan.json'
CAL = ROOT / 'calibration.json'
read = archive.read
ARMS = ('native', 'directional', 'equal_gain')


def detail(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    fine = cv2.GaussianBlur(gray, (0,0), .65)
    coarse = cv2.GaussianBlur(gray, (0,0), 1.8)
    scores = []
    for axis in ((1,0),(0,1)):
        energies = []
        for buffer in (fine,coarse):
            gradient = cv2.Sobel(buffer,cv2.CV_32F,*axis,ksize=3,scale=.125)
            energy = (gradient[8:-8,8:-8]**2).reshape(15,16,15,16).mean(axis=(1,3)).ravel()
            energies.append(energy)
        hi, lo = energies
        selected = np.argsort(lo,kind='stable')[-56:]
        scores.append(float(np.median(np.sqrt((hi[selected]+.25)/(lo[selected]+.25)))))
    return np.array(scores)


def recover(image, fit):
    score=detail(image)
    limit=np.asarray(fit['lower'])
    scale=np.maximum(np.asarray(fit['median'])-limit,.08)
    gain=np.clip((limit-score)/scale,0.,.8)
    if not gain.any():
        return dict.fromkeys(ARMS,image),score,gain
    data=image.astype(np.float32)
    kernel=cv2.getGaussianKernel(9,1.55)
    identity=np.ones(1)
    bands=(data-cv2.sepFilter2D(data,-1,kernel,identity),
           data-cv2.sepFilter2D(data,-1,identity,kernel))
    def inverse(weights):
        sharpened=data+weights[0]*bands[0]+weights[1]*bands[1]
        return np.rint(np.clip(sharpened,0,255)).astype(np.uint8)
    return dict(native=image,directional=inverse(gain),equal_gain=inverse([gain.mean()]*2)),score,gain


def fixture():
    rng=np.random.default_rng(483)
    image=cv2.GaussianBlur(rng.integers(0,256,(256,256,3),dtype=np.uint8),(5,5),.85)
    blurred=cv2.sepFilter2D(image,-1,cv2.getGaussianKernel(11,1.9),np.ones(1))
    reference=detail(image)
    assert detail(blurred)[0] < reference[0] - .03
    rule=dict(lower=(reference-.03).tolist(),median=reference.tolist())
    arms,_,gain=recover(image,rule)
    assert gain.max()==0 and all(im is image for im in arms.values())
    arms,_,gain=recover(blurred,rule)
    assert gain[0]>0 and archive.history.rmse(arms['directional'],image) < archive.history.rmse(blurred,image)


def freeze():
    assert not PLAN.exists()
    cv2.setNumThreads(1)
    fixture()
    roster=archive.checked()
    files=(Path(__file__),ROOT/'CPU.sbatch',archive.PLAN,archive.SPLIT,archive.SENSOR,Path(archive.__file__))
    plan=dict(sources={str(path):sha(path) for path in files},positional_fit=roster['fit_episodes'],
              original_dataset=roster['data'],windows='fractional original episode at .25, .5 and .75; independent held uses .25 and .75',
              filter='Measure the ratio of fine-to-coarse oriented gradient energies on 56 textured tiles. '
                     'If below the lower clean boundary along an axis, restore bounded directional detail. '
                     'Equal gain comparison preserves the total gain.',
              calibration='Per task and axis, 5th percentile (lower) of clean episode minima minus 0.015; median reference, range scaled by at least 0.08.',
              comparison='Apply frozen rule to the originally observed exterior frame. Same-state raw RGB used for pixel scoring only.',
              gate='At least 3% mean pixel RMSE improvement on the complete Gaussian/motion/zoom subset, '
                   'at least eight blur cases activated, held clean mean edit RMSE <=0.5/255.',
              original_only=True, optimizer_updates=0, plus_fit_inputs=0, scored_rollouts=0)
    plan['identity_sha256']=digest(plan)
    write(PLAN,plan)
    print('CLEAN_EDGE_RESTORATION_LOCKED',plan['identity_sha256'],flush=True)


def checked():
    plan=read(PLAN)
    assert plan['identity_sha256']==digest({k:v for k,v in plan.items() if k!='identity_sha256'})
    assert all(sha(p)==h for p,h in plan['sources'].items())
    return plan


def frames(repo, episode, fractions):
    path=archive.history.ROOT/'phase1/assets'/repo/'videos/chunk-000/observation.images.image'/f"episode_{episode['episode_index']:06d}.mp4"
    selected=[int((episode['length']-1)*f) for f in fractions]
    positions=set(selected)
    decoded={}
    with av.open(str(path)) as stream:
        stream.streams.video[0].codec_context.thread_count=1
        for i, frame in enumerate(stream.decode(video=0)):
            if i in positions:
                decoded[i]=frame.to_ndarray(format='rgb24')
            if i==selected[-1]:
                break
    assert len(decoded)==len(selected)
    return [(i,decoded[i]) for i in selected],path


def fit(plan, entries):
    assert not CAL.exists()
    train=[r for r in entries if r['split']=='train']
    assert set(r['episode_index'] for r in train)==set(plan['positional_fit'])
    def collect(entry):
        values,path=frames(plan['original_dataset'],entry,(.25,.5,.75))
        arr=np.stack([detail(image) for _,image in values])
        return dict(episode=entry['episode_index'],instruction=entry['instruction'],video=str(path),sha256=sha(path),
                    frames=[i for i,_ in values],scores=arr.tolist())
    by_task=defaultdict(list)
    records=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(collect,train):
            records.append(row)
            by_task[row['instruction']].append(row['scores'])
            if len(records)%75==0:
                print('CLEAN_EDGE_FIT_EPISODES',len(records),flush=True)
    rules={}
    for instruction,values in by_task.items():
        a=np.asarray(values)
        target=np.quantile(a.min(axis=1),.05,axis=0,method='lower')-.015
        rules[instruction]=dict(lower=target.tolist(),median=np.median(a,axis=(0,1)).tolist())
    assert len(records)==308 and len(rules)==10
    result=dict(plan=plan['identity_sha256'],train=records,rules=rules,plus_fit_inputs=0,optimizer_updates=0)
    write(CAL,result)
    return rules


def report():
    cv2.setNumThreads(1)
    plan=checked()
    rows=read(archive.SPLIT)['episodes']
    rules=fit(plan,rows)
    def held_check(episode):
        values,_=frames(plan['original_dataset'],episode,(.25,.75))
        return [dict(episode=episode['episode_index'],frame=i,
                     error={name:archive.history.rmse(edited,image) for name,edited in recover(image,rules[episode['instruction']])[0].items()})
                for i,image in values]
    held=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(held_check,[r for r in rows if r['split']=='validation']):
            held.extend(result)
    sensor=[]
    source=archive.checked()
    previous=archive.history.checked()
    for case,capture in sorted(source['captures'].items()):
        row=capture['receipt']
        file=row['pixel_receipt']
        assert sha(file)==row['pixel_receipt_sha256']
        instruction=read(previous['cases'][case]['case']['canonical_start_reference'])['instruction']
        windows=[]
        with np.load(file,allow_pickle=False) as pack:
            for step in source['steps']:
                image,target=pack[f'distorted_{step}'],pack[f'raw_{step}']
                arms,score,gain=recover(image,rules[instruction])
                windows.append(dict(step=step,score=score.tolist(),gain=gain.tolist(),
                                    errors={name:archive.history.rmse(im,target) for name,im in arms.items()}))
        sensor.append(dict(case=case,noise=row['noise'],windows=windows))
    hard=[r for r in sensor if (r['noise']-1)//10 in (0,1,2)]
    assert len(sensor)==40 and len(hard)==22 and len(held)==142
    def summarize(selected):
        return dict(cases=len(selected),pixel_error={arm:float(np.mean([np.mean([w['errors'][arm] for w in r['windows']])
                                                                for r in selected])) for arm in ARMS},
                    edited=sum(any(max(w['gain'])>0 for w in r['windows']) for r in selected))
    blur=summarize(hard)
    clean={arm:float(np.mean([r['error'][arm] for r in held])) for arm in ARMS}
    eligible=(blur['pixel_error']['directional']<=.97*blur['pixel_error']['native']
              and blur['edited']>=8 and clean['directional']<=.5)
    families={name:summarize([r for r in sensor if (r['noise']-1)//10==i]) for i,name in enumerate(archive.FAMILIES)}
    path=ROOT/'verified_pixels.json'
    assert not path.exists()
    write(path,dict(plan=plan['identity_sha256'],calibration_sha256=sha(CAL),blur=blur,clean=clean,by_family=families,
                    held=held,sensor=sensor,eligible_for_actions=eligible,optimizer_updates=0,plus_fit_inputs=0,scored_rollouts=0))
    print('CLEAN_EDGE_RESTORATION_CHECKED',blur,clean,'eligible',eligible,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','run'))
    {'freeze':freeze,'run':report}[cli.parse_args().stage]()
