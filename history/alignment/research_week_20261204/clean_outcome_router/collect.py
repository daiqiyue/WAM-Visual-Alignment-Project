"""Collect a native and a retrieval rollout from each original clean start."""

import multiprocessing as mp
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch

from research_week_20261204.local_grasp_likelihood.run import CurrentObservation, Extractor, live_allocation
from research_week_20261204.scene_retrieval_alignment.full_panel import ALIGN, W, read, sha, write
from research_week_20261204.scene_visual.commands import commands
from research_week_20261204.scene_visual.validate import RangeFile, labels, load
from .renderer import digest, serve
from .signals import proposal

HERE = Path(__file__).resolve().parent
PRIOR = W/'donor_transfer_prior'
LAYOUT = W/'scene_visual/GPU_7557977/models.json'
CAMERA = ALIGN/'v142_projected_grasp/completed.json'
INSTRUCTIONS = W/'motion_direct/clean_motion_weights.json'
SHARDS = ((0,9),(1,8),(2,7),(3,6),(4,),(5,))


def receive(pipe, worker):
    if not pipe.poll(180):
        raise RuntimeError(f'Renderer did not send input within 180 seconds (alive={worker.is_alive()})')
    message = pipe.recv()
    if message[0]=='error':
        raise RuntimeError(message[1])
    return message


def run_task(ext, task, folder, smoke, pipe, worker):
    spec = labels.checked()['tasks'][str(task)]
    split, bank = load(task)
    records = {r['episode']:r for r in spec['records']}
    instruction = {v:k for k,v in read(INSTRUCTIONS)['instruction_map'].items()}[task]
    cameras = read(CAMERA)['camera_calibration'][instruction]['geometry']
    model = read(LAYOUT)[str(task)]
    assert [m['name'] for m in model]==split['names']
    train = PRIOR/'train_7580293'/f'task_{task}/verified.json'
    valid = PRIOR/'validation_7580294'/f'task_{task}/verified.json'
    assert sha(train)==read(PRIOR/'weights_7580296.json')['sources'][str(train)]
    assert sha(valid)==read(PRIOR/'clean_7580297/verified.json')['sources'][str(valid)]
    expected = {g['episode']:g['init_sha256'] for p in (train,valid) for g in read(p)['rows']}
    ids = split['train_ids']+split['val_ids']
    assert set(ids)==set(expected)
    if smoke:
        ids = [split['train_ids'][0],split['val_ids'][0]]
    folder.mkdir()
    rows = []
    with RangeFile(spec['url'],byte_limit=384*1024**2) as stream, h5py.File(stream,'r') as db:
        for e in ids:
            example = records[e]
            category = 'train' if e in split['train_ids'] else 'validation'
            assert example['split']==category
            g = db['data'][example['raw_demo']]
            model_xml = g.attrs['model_file']
            xml = model_xml.decode() if isinstance(model_xml,bytes) else model_xml
            state0,state1 = g['states'][:2]
            warm = g['actions'][0]
            trial = (spec['bddl'],xml,state0,state1,warm)
            features, outcomes = None, {}
            original_image_hashes = [digest(np.ascontiguousarray(g['obs/'+name][0][::-1,::-1])) for name in ('agentview_rgb','eye_in_hand_rgb')]
            for arm in ('native','retrieval'):
                random.seed(7)
                np.random.seed(7)
                torch.manual_seed(7)
                torch.cuda.manual_seed_all(7)
                if hasattr(ext.rt,'reference_cache'):
                    ext.rt.reference_cache.clear()
                print('begin',task,e,arm,flush=True)
                pipe.send(('trial',trial))
                kind,sig = receive(pipe,worker)
                assert kind=='start' and sig==expected[e],(task,e,arm,'physical start')
                chunks = 0
                while True:
                    kind,payload = receive(pipe,worker)
                    if kind=='result':
                        assert chunks==payload['chunks']==(payload['steps']+7)//8
                        outcomes[arm] = payload
                        break
                    assert kind=='observe'
                    current = CurrentObservation(*payload,instruction)
                    k = 8*chunks
                    if not k:
                        first_inputs = list(map(digest,payload))
                        first = ext.rt.predict_action(current,7)
                        first_sha = digest(first)
                        if arm=='native':
                            donor,shift,retrieval,action,visual = proposal(ext,current,[b for b in bank if b['e']!=e],cameras,model,first)
                            assert e!=donor['e'] and donor['e'] in split['train_ids']
                            features = dict(action=action,visual=visual,donor=donor['e'],start=first_inputs,first_native=first_sha,
                                            first_retrieval=digest(retrieval),archive_rgb_exact=[a==b for a,b in zip(original_image_hashes,first_inputs[:2])])
                        else:
                            assert first_inputs==features['start'] and first_sha==features['first_native'],(task,e,'paired first input')
                        print('matched initial input',task,e,arm,flush=True)
                    if arm=='native' or k>=len(donor['cmd']):
                        packet = first.copy() if not k else ext.rt.predict_action(current,7+chunks)
                    else:
                        prefix = retrieval if not k else commands(donor,shift,current.proprio,k)
                        packet = prefix.astype(np.float64)
                        if len(prefix)<8:
                            packet=ext.rt.predict_action(current,7+chunks).copy()
                            packet[:len(prefix)]=prefix
                    assert packet.shape==(8,7) and np.isfinite(packet).all()
                    chunks += 1
                    pipe.send(('packet',packet))
                print(task,e,arm,outcomes[arm]['success'],outcomes[arm]['steps'],flush=True)
            row = dict(task=task,episode=e,split=category,**features,outcomes=outcomes,init=expected[e])
            rows.append(row)
            write(folder/f'episode_{e}.json',row)
    sources = {str(p):sha(p) for p in (train,valid,CAMERA,LAYOUT,INSTRUCTIONS)}
    write(folder/'verified.json',dict(rows=rows,smoke=smoke,task=task,sources=sources,protocol=sha(HERE/'protocol.md'),
                                      code=sha(Path(__file__)),signals=sha(HERE/'signals.py'),
                                      renderer=sha(HERE/'renderer.py'),plus_training_inputs=0))


@torch.no_grad()
def main(index):
    job = live_allocation()
    smoke = index==-1
    out = HERE/(f"smoke_{job['JobId']}" if smoke else f"paired_{job['JobId']}")
    out.mkdir()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    assert sha(LAYOUT)==read(LAYOUT.with_name('verified.json'))['assets'][str(LAYOUT)]
    ctx = mp.get_context('spawn')
    parent,child = ctx.Pipe()
    renderer = ctx.Process(target=serve,args=(child,str(out),str(labels.probe.mine.VENDOR),str(labels.ROOT/'phase1/configs/libero')))
    renderer.start()
    child.close()
    try:
        assert receive(parent,renderer)==('ready',)
        with TemporaryDirectory() as tmp:
            ext = Extractor(Path(tmp)/'runtime')
            assert ext.point['receipt']['sha256']==read(W/'motion_direct/lock.json')['checkpoint_sha256']
            tasks = (6,) if smoke else SHARDS[index]
            for i in tasks:
                run_task(ext,i,out/f'task_{i}',smoke,parent,renderer)
            ext.verify()
    finally:
        if renderer.is_alive():
            try:
                parent.send(('stop',))
            except (OSError,BrokenPipeError):
                pass
        parent.close()
        renderer.join(timeout=12)
        if renderer.is_alive():
            renderer.terminate()
            renderer.join(timeout=5)
    write(out/'approved.json',dict(tasks=tasks,smoke=smoke,protocol=sha(HERE/'protocol.md'),
                                   allocation=job,gpu=torch.cuda.get_device_name(0),plus_training_inputs=0))


if __name__=='__main__':
    main(int(sys.argv[1]))
