"""Recover only failed tasks while keeping the paired-outcome collector unchanged."""

import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import collect as c
from .recovery_renderer import serve

PROBE=c.HERE/'reset_probe_7581283/verified.json'


class CanonicalPair:
    def __init__(self,pipe,ids,expected,out):
        self.pipe=pipe
        self.ids=ids
        self.expected=expected
        self.out=out
        self.trials=0

    def send(self,msg):
        if msg[0]!='trial':
            return self.pipe.send(msg)
        self.e=self.ids[self.trials//2]
        self.arm='native' if self.trials%2==0 else 'retrieval'
        self.trials+=1
        self.initial=True
        self.pipe.send(('trial',msg[1],self.expected[self.e]))

    def poll(self,timeout):
        return self.pipe.poll(timeout)

    def recv(self):
        message=self.pipe.recv()
        kind=message[0]
        if kind=='start':
            _,signature,delta=message
            self.delta=delta
            assert signature==self.expected[self.e]
            return kind,signature
        if kind!='observe' or not self.initial:
            return message
        self.initial=False
        raw=message[1]
        if self.arm=='native':
            self.common=tuple(x.copy() for x in raw)
        assert np.array_equal(raw[2],self.common[2])
        diff=[]
        for a,b in zip(raw[:2],self.common[:2],strict=True):
            d=abs(a.astype(np.int16)-b.astype(np.int16))
            diff.append(dict(mean=float(d.mean()),maximum=int(d.max())))
        audit=dict(episode=self.e,arm=self.arm,qacc_repaired_max_delta=self.delta,
                   live=list(map(c.digest,raw)),common=list(map(c.digest,self.common)),camera_pixel_difference=diff)
        c.write(self.out/f'init_{self.e}_{self.arm}.json',audit)
        return kind,self.common


def archive_starts(task):
    paths=(c.PRIOR/'train_7580293'/f'task_{task}/verified.json',c.PRIOR/'validation_7580294'/f'task_{task}/verified.json')
    return {g['episode']:g['init_sha256'] for p in paths for g in c.read(p)['rows']}


@torch.no_grad()
def main(shard,smoke):
    alloc=c.live_allocation()
    out=c.HERE/f"{'recovered_smoke' if smoke else 'paired'}_{alloc['JobId']}"
    out.mkdir()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    assert c.sha(c.LAYOUT)==c.read(c.LAYOUT.with_name('verified.json'))['assets'][str(c.LAYOUT)]
    assert c.read(PROBE)['scored_rollouts']==0
    ctx=mp.get_context('spawn')
    parent,child=ctx.Pipe()
    renderer=ctx.Process(target=serve,args=(child,str(out),str(c.labels.probe.mine.VENDOR),str(c.labels.ROOT/'phase1/configs/libero')))
    renderer.start()
    child.close()
    try:
        assert c.receive(parent,renderer)==('ready',)
        with TemporaryDirectory() as tmp:
            ext=c.Extractor(Path(tmp)/'runtime')
            assert ext.point['receipt']['sha256']==c.read(c.W/'motion_direct/lock.json')['checkpoint_sha256']
            tasks=(1,2) if smoke else c.SHARDS[shard]
            for task in tasks:
                split,_=c.load(task)
                ids=split['train_ids']+split['val_ids']
                if smoke:
                    ids=[split['train_ids'][0],split['val_ids'][0]]
                folder=out/f'task_{task}'
                wrapper=CanonicalPair(parent,ids,archive_starts(task),folder)
                c.run_task(ext,task,folder,smoke,wrapper,renderer)
                assert wrapper.trials==2*len(ids)
                audit=sorted(folder.glob('init_*.json'))
                assert len(audit)==2*len(ids)
                p=folder/'verified.json'
                verified=c.read(p)
                verified['renderer']=c.sha(c.HERE/'recovery_renderer.py')
                verified['recovery']=dict(code=c.sha(Path(__file__)),protocol=c.sha(c.HERE/'recovery_protocol.md'),
                                          probe=c.sha(PROBE),audit={str(q):c.sha(q) for q in audit})
                c.write(p,verified)
            ext.verify()
    finally:
        if renderer.is_alive():
            try:
                parent.send(('stop',))
            except OSError:
                pass
        parent.close()
        renderer.join(timeout=12)
        if renderer.is_alive():
            renderer.terminate()
            renderer.join(timeout=5)
    c.write(out/'approved.json',dict(tasks=tasks,smoke=smoke,protocol=c.sha(c.HERE/'protocol.md'),allocation=alloc,
                                     gpu=torch.cuda.get_device_name(0),plus_training_inputs=0,recovery=True))


if __name__=='__main__':
    i=int(sys.argv[1])
    main(i,i<0)
