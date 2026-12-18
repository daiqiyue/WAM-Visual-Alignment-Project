"""Run the failing native arm in a fresh camera-renderer process, as a diagnostic."""

import multiprocessing as mp
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch

from . import collect as c
from .precision_renderer import serve


@torch.no_grad()
def main():
    allocation = c.live_allocation()
    out = c.HERE / f"precision_isolation_{allocation['JobId']}"
    out.mkdir()
    task, episode = 9, 61
    snapshot_path = c.HERE / 'headless_refs_7581779/task_9.json'
    provenance = c.read(snapshot_path)
    assert all(c.sha(Path(source)) == digest for source, digest in provenance['archives'].items())
    snapshot = provenance['rows'][str(episode)]
    spec = c.labels.checked()['tasks'][str(task)]
    record = next(r for r in spec['records'] if r['episode'] == episode)
    instruction = {v: k for k, v in c.read(c.INSTRUCTIONS)['instruction_map'].items()}[task]
    with c.RangeFile(spec['url'], byte_limit=384*1024**2) as stream, h5py.File(stream, 'r') as db:
        group = db['data'][record['raw_demo']]
        model_xml = group.attrs['model_file']
        xml = model_xml.decode() if isinstance(model_xml, bytes) else model_xml
        s0, s1 = group['states'][:2]
        trial = (spec['bddl'], xml, s0, s1, group['actions'][0])
    ctx = mp.get_context('spawn')
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=serve, args=(child, str(out), str(c.labels.probe.mine.VENDOR),
                                             str(c.labels.ROOT/'phase1/configs/libero')))
    worker.start()
    child.close()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    emitted = []
    try:
        assert c.receive(parent, worker) == ('ready',)
        with TemporaryDirectory() as tmp:
            ext = c.Extractor(Path(tmp)/'runtime')
            assert ext.point['receipt']['sha256'] == c.read(c.W/'motion_direct/lock.json')['checkpoint_sha256']
            random.seed(7)
            np.random.seed(7)
            torch.manual_seed(7)
            torch.cuda.manual_seed_all(7)
            if hasattr(ext.rt, 'reference_cache'):
                ext.rt.reference_cache.clear()
            parent.send(('trial', trial, snapshot))
            kind, physical, repair = c.receive(parent, worker)
            assert kind == 'start' and physical == snapshot['digests']
            output = None
            while output is None:
                kind, payload = c.receive(parent, worker)
                if kind == 'result':
                    output = payload
                    continue
                assert kind == 'observe'
                if not emitted:
                    c.write(out/'initial.json', dict(physical=physical, repair=repair,
                                                   observation=list(map(c.digest, payload))))
                packet = ext.rt.predict_action(c.CurrentObservation(*payload, instruction), 7+len(emitted))
                assert packet.shape == (8, 7) and np.isfinite(packet).all()
                emitted.append(c.digest(packet))
                c.write(out/'attempt.json', dict(task=task, episode=episode, sent_packets=emitted))
                parent.send(('packet', packet))
            assert len(emitted) == output['chunks'] == (output['steps']+7)//8
            ext.verify()
        c.write(out/'verified.json', dict(termination=output, task=task, episode=episode, arm='native',
                                        fit_eligible=False, snapshot=c.sha(snapshot_path), packets=emitted))
    finally:
        if worker.is_alive():
            try:
                parent.send(('stop',))
            except OSError:
                pass
        parent.close()
        worker.join(12)
        if worker.is_alive():
            worker.terminate()
            worker.join(5)
        c.write(out/'renderer_exit.json', dict(exit_code=worker.exitcode, sent_packets=len(emitted)))


if __name__ == '__main__':
    main()
