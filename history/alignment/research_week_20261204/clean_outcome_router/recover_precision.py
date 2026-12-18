"""Collect the rejected third shard with verified exact controller restoration."""

import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import collect as c
from .recover import CanonicalPair, archive_starts
from .precision_renderer import serve

PROBES=[c.HERE/f'reset_probe_{job}/verified.json' for job in (7581589,7581717)]
PROTOCOL=c.HERE/'precision_protocol.md'


class Pair(CanonicalPair):
    def __init__(self,pipe,ids,expected,out,refs):
        super().__init__(pipe,ids,expected,out)
        self.refs=refs

    def send(self,msg):
        if msg[0]!='trial':
            return self.pipe.send(msg)
        self.e=self.ids[self.trials//2]
        self.arm='native' if self.trials%2==0 else 'retrieval'
        self.trials+=1
        self.initial=True
        snapshot=self.refs[str(self.e)]
        assert snapshot['digests']==self.expected[self.e]
        self.pipe.send(('trial',msg[1],snapshot))

    def recv(self):
        msg=self.pipe.recv()
        kind=msg[0]
        if kind=='start':
            _,signature,self.repair=msg
            assert signature==self.expected[self.e]
            return kind,signature
        if kind!='observe' or not self.initial:
            return msg
        self.initial=False
        images=msg[1]
        if self.arm=='native':
            self.common=tuple(x.copy() for x in images)
        assert np.array_equal(images[2],self.common[2])
        differences=[]
        for a,b in zip(images[:2],self.common[:2],strict=True):
            d=abs(a.astype(np.int16)-b.astype(np.int16))
            differences.append(dict(mean=float(d.mean()),maximum=int(d.max())))
        c.write(self.out/f'init_{self.e}_{self.arm}.json',dict(episode=self.e,arm=self.arm,repair=self.repair,
            live=list(map(c.digest,images)),common=list(map(c.digest,self.common)),camera_pixel_difference=differences))
        return kind,self.common


@torch.no_grad()
def main(snapshot_dir,tasks):
    alloc=c.live_allocation()
    out=c.HERE/f"paired_{alloc['JobId']}"
    out.mkdir()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    assert c.sha(c.LAYOUT)==c.read(c.LAYOUT.with_name('verified.json'))['assets'][str(c.LAYOUT)]
    assert tuple(tasks) in (c.SHARDS[2],(9,))
    for p in PROBES:
        assert c.read(p)['scored_rollouts']==0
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
            for task in tasks:
                split,_=c.load(task)
                ids=split['train_ids']+split['val_ids']
                folder=out/f'task_{task}'
                refs=snapshot_dir/f'task_{task}.json'
                snapshot=c.read(refs)
                assert snapshot['task']==task and set(map(int,snapshot['rows']))==set(ids)
                assert snapshot['code']==c.sha(c.HERE/'headless_references.py')
                assert all(c.sha(Path(path))==h for path,h in snapshot['archives'].items())
                wrapper=Pair(parent,ids,archive_starts(task),folder,snapshot['rows'])
                c.run_task(ext,task,folder,False,wrapper,renderer)
                assert wrapper.trials==2*len(ids)
                p=folder/'verified.json'
                verified=c.read(p)
                verified['renderer']=c.sha(c.HERE/'precision_renderer.py')
                verified['precision']=dict(code=c.sha(Path(__file__)),protocol=c.sha(PROTOCOL),
                    probes={str(path):c.sha(path) for path in PROBES},snapshot=str(refs),snapshot_sha256=c.sha(refs),
                    audit={str(q):c.sha(q) for q in sorted(folder.glob('init_*.json'))})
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
    c.write(out/'approved.json',dict(tasks=tasks,smoke=False,protocol=c.sha(c.HERE/'protocol.md'),allocation=alloc,
                                     gpu=torch.cuda.get_device_name(0),plus_training_inputs=0,precision=True))


if __name__=='__main__':
    main(Path(sys.argv[1]).absolute(),tuple(map(int,sys.argv[2:])))
