"""Bind the successful parity receipt to the checkpoint in its frozen transport lock."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
LOCK = HERE/'confirmation_transport_lock.json'
OUTPUT = HERE/'confirmation_transport_bound.json'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def bind(source):
    lock, smoke = read(LOCK), read(source)
    assert smoke['lock']==digest(LOCK) and smoke['passed']==len(lock['rows'])==len(smoke['rows'])==3
    assert smoke['confirmation_cases']==lock['confirmation_cases']==lock['plus_training_inputs']==0
    checkpoint = lock['checkpoint']
    audited = {}
    for actual, expected in zip(smoke['rows'],lock['rows'],strict=True):
        assert actual['case']==expected['case']['case_id'] and actual['method']==expected['method']
        receipt = Path(actual['receipt'])
        replay, old = read(receipt), read(Path(expected['expected']))
        assert replay['execution']==digest(LOCK) and replay['checkpoint']==checkpoint['digest']
        assert replay['choice']==expected['actor'] and replay['method']==expected['method']
        for key in ('first','first_packet','success','steps','reason'):
            assert replay[key]==old[key]
        for name in ('actions.npy','action_trace.jsonl'):
            assert replay['assets'][name]==old['assets'][name]==digest(receipt.with_name(name))
        audited[str(receipt)] = digest(receipt)
    result = dict(smoke,checkpoint=checkpoint,transport_receipt=str(source),transport_receipt_sha256=digest(source),
                  binder_sha256=digest(Path(__file__)),audit=audited)
    with OUTPUT.open('x') as handle:
        json.dump(result,handle,indent=2,allow_nan=False)
        handle.write('\n')
    print('Checkpoint bound to all three archived parity trajectories',checkpoint['digest'],flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    bind(cli.parse_args().source.absolute())
