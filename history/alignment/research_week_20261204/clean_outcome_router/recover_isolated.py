"""Collect task 9 without carrying a camera renderer across rollouts."""

import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

from . import collect as c
from .precision_renderer import serve
from .recover import archive_starts
from .recover_precision import Pair, PROBES, PROTOCOL


ISOLATION = Path(__file__).with_name('precision_isolation_7582200')


class RendererByTrial:
    def __init__(self, root):
        self.root = root
        self.ctx = mp.get_context('spawn')
        self.worker = None
        self.pipe = None
        self.index = 0
        self.dest = None

    def send(self, msg):
        if msg[0] == 'trial':
            assert self.worker is None
            self.dest = self.root/f'render_{self.index:03d}'
            self.dest.mkdir()
            self.index += 1
            self.pipe, child = self.ctx.Pipe()
            self.worker = self.ctx.Process(target=serve, args=(child,str(self.dest),
                str(c.labels.probe.mine.VENDOR),str(c.labels.ROOT/'phase1/configs/libero')))
            self.worker.start()
            child.close()
            assert c.receive(self, self) == ('ready',)
        self.pipe.send(msg)

    def recv(self):
        message = self.pipe.recv()
        if message[0] == 'result':
            self.close(scored=True)
        return message

    def poll(self, timeout):
        return self.pipe.poll(timeout)

    def is_alive(self):
        return self.worker is not None and self.worker.is_alive()

    def close(self, scored=False):
        if self.worker is None:
            return
        if self.is_alive():
            try:
                self.pipe.send(('stop',))
            except OSError:
                pass
        self.pipe.close()
        self.worker.join(12)
        if self.is_alive():
            self.worker.terminate()
            self.worker.join(5)
        c.write(self.dest/'exit.json',dict(exit_code=self.worker.exitcode, scored=scored))
        self.worker = self.pipe = None


@torch.no_grad()
def main():
    allocation = c.live_allocation()
    out = c.HERE/f"paired_{allocation['JobId']}"
    out.mkdir()
    smoke = c.read(ISOLATION/'verified.json')
    assert (smoke['task'],smoke['episode'],smoke['arm'],smoke['fit_eligible']) == (9,61,'native',False)
    assert c.read(ISOLATION/'renderer_exit.json')['exit_code'] == 0
    refs = c.HERE/'headless_refs_7581779/task_9.json'
    snapshot = c.read(refs)
    assert smoke['snapshot'] == c.sha(refs) and snapshot['task'] == 9
    assert snapshot['code'] == c.sha(c.HERE/'headless_references.py')
    assert all(c.sha(Path(path)) == digest for path,digest in snapshot['archives'].items())
    assert all(c.read(p)['scored_rollouts'] == 0 for p in PROBES)
    assert c.sha(c.LAYOUT) == c.read(c.LAYOUT.with_name('verified.json'))['assets'][str(c.LAYOUT)]
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    split, _ = c.load(9)
    ids = split['train_ids']+split['val_ids']
    assert set(map(int,snapshot['rows'])) == set(ids)
    renderer = RendererByTrial(out)
    folder = out/'task_9'
    wrapper = Pair(renderer,ids,archive_starts(9),folder,snapshot['rows'])
    try:
        with TemporaryDirectory() as tmp:
            ext = c.Extractor(Path(tmp)/'runtime')
            assert ext.point['receipt']['sha256'] == c.read(c.W/'motion_direct/lock.json')['checkpoint_sha256']
            c.run_task(ext,9,folder,False,wrapper,renderer)
            ext.verify()
    finally:
        renderer.close()
    assert wrapper.trials == renderer.index == 2*len(ids)
    path = folder/'verified.json'
    proof = c.read(path)
    exits = sorted(out.glob('render_*/exit.json'))
    assert len(exits) == 2*len(ids) and all(c.read(p)['scored'] for p in exits)
    proof['renderer'] = c.sha(c.HERE/'precision_renderer.py')
    proof['precision'] = dict(code=c.sha(c.HERE/'recover_precision.py'),protocol=c.sha(PROTOCOL),
        probes={str(p):c.sha(p) for p in PROBES},snapshot=str(refs),snapshot_sha256=c.sha(refs),
        audit={str(p):c.sha(p) for p in sorted(folder.glob('init_*.json'))},
        isolated=dict(code=c.sha(Path(__file__)),qualifier=c.sha(ISOLATION/'verified.json'),
                      exits={str(p):c.sha(p) for p in exits}))
    c.write(path,proof)
    c.write(out/'approved.json',dict(tasks=[9],smoke=False,protocol=c.sha(c.HERE/'protocol.md'),
        allocation=allocation,gpu=torch.cuda.get_device_name(0),plus_training_inputs=0,precision=True))


if __name__ == '__main__':
    assert len(sys.argv) == 1
    main()
