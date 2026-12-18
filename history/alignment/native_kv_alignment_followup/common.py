"""Frozen protocol, explicit resumption and byte-bounded model storage."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess


BASE = Path(__file__).resolve().parent
ROOT = BASE.parent.parent
SHARED = Path('/path/to/shared')
ASSETS = SHARED/'assets/cosmos_visual_alignment/native_kv_alignment_followup'
ARMS = ('matched_native', 'joint_current_key_value')
START, QUALIFY, UPDATES = 10000, 16, 5000
CAP, OWN_RESERVATION, OTHER_RESERVATION = 400_000_000_000, 800_000_000, 512_000_000


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda: stream.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.partial')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
    temp.replace(path)


def checked():
    p = read(BASE/'execution_plan.json')
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k != 'identity_sha256'})
    for name, value in p['sources'].items():
        assert sha(ROOT/name) == value, name
    auth = read(BASE/'authorization.json')
    assert auth['answer'] == '解除训练暂停，执行这轮配对实验'
    assert auth['science_plan_sha256'] == read(BASE/'plan.json')['identity_sha256']
    return p


@contextmanager
def storage_room():
    # Shared with all existing v107-compatible checkpoint writers.
    with (ROOT/'alignment/v107_action_key_main/storage.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        actual = int(subprocess.check_output(['du','-sx','-B1','--',str(SHARED)], text=True).split()[0])
        own = int(subprocess.check_output(['du','-sx','-B1','--',str(ASSETS)], text=True).split()[0]) if ASSETS.exists() else 0
        forecast = actual + max(0, OWN_RESERVATION-own) + OTHER_RESERVATION
        assert forecast <= CAP, (actual, own, forecast, CAP)
        try:
            yield dict(allocated_bytes=actual, own_bytes=own, own_max_bytes=OWN_RESERVATION,
                       other_inflight_bytes_reserved=OTHER_RESERVATION, projected_bytes=forecast, limit=CAP)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def done(job):
    raw = subprocess.check_output(['sacct','-X','-n','-P','-j',str(job),'-o','JobIDRaw,State,ExitCode'],text=True).strip()
    assert raw == f'{job}|COMPLETED|0:0', raw


def snapshot(out, p):
    for relative in p['sources']:
        source = ROOT/relative
        dest = out/'source_snapshot'/relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve().is_relative_to(SHARED.resolve()):
            dest.symlink_to(source.resolve())
        else:
            dest.write_bytes(source.read_bytes())
