"""Paths, immutable plans and the user-requested shared-storage ceiling."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'alignment/v33'
SHARED = Path('/path/to/shared')
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v33_clean_encoder_alignment'
LIMIT_BYTES = 400_000_000_000
METHODS = ('relation', 'cross_view', 'temporal_stage')


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f'.partial.{os.getpid()}')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def storage_check(anticipated_bytes=0):
    raw = subprocess.check_output(['du', '-sx', '-B1', str(SHARED)], text=True)
    used = int(raw.split()[0])
    record = dict(utc=now(), measured_allocated_bytes=used,
                  shared_directory=str(SHARED), limit_bytes=LIMIT_BYTES,
                  anticipated_new_bytes=anticipated_bytes,
                  passed=used + anticipated_bytes <= LIMIT_BYTES)
    with (BASE / 'storage_usage.jsonl').open('a') as stream:
        stream.write(json.dumps(record) + '\n')
    assert record['passed'], record
    return record


def allocation():
    job = os.environ['SLURM_JOB_ID']
    raw = subprocess.check_output(['scontrol', 'show', 'job', '-o', job], text=True)
    fields = dict(value.split('=', 1) for value in raw.split() if '=' in value)
    assert fields['Account'] == 'ece' and fields['Partition'] == 'coe-gpu'
    assert fields['QOS'] == 'coe-ice'
    return fields


def load_plan():
    plan = json.loads((BASE / 'experiment_plan.json').read_text())
    assert plan['identity_sha256'] == digest({key: value for key, value in plan.items() if key != 'identity_sha256'})
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    return plan
