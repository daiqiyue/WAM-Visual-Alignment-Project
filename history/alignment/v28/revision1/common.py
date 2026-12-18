import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SETTINGS = ('old_aug', 'old_memory', 'full_aug', 'full_memory')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write_new(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)


def gate():
    plan = read(HERE / 'evidence/plan.json')
    assert digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    return plan


def completed(job):
    text = subprocess.check_output(['sacct', '-n', '-P', '-j', str(job), '--format=JobID,State,ElapsedRaw,ExitCode'], text=True)
    row = next(x.split('|') for x in text.splitlines() if x.split('|')[0] == str(job))
    assert row[1] == 'COMPLETED' and row[3] == '0:0', row
    return int(row[2])
