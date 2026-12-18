"""Artifact/source guards shared by CPU admission, evaluation and reporting."""
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parents[1]
PARENT = ROOT / 'alignment/v12/budget1000'


def read(path): return json.loads(Path(path).read_text())


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(8 * 1024 ** 2), b''): result.update(part)
    return result.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write_new(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    assert not path.exists(), 'Preserve completed evidence: ' + str(path)
    path.write_text(json.dumps(value, indent=2) + '\n')


def verify_plan(path):
    plan = read(path)
    assert digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    for name, expected in {**plan['sources'], **plan.get('evidence_sha256', {})}.items():
        assert sha(ROOT / name) == expected, name
    return plan


def pipeline(authorized=False):
    plan = verify_plan(BASE / 'evidence/plan.json')
    frozen = verify_plan(HERE / 'evidence/pipeline_plan.json')
    assert frozen['training_plan_sha256'] == plan['identity_sha256']
    if authorized:
        authorization = BASE / 'evidence/budget_authorization.json'
        assert authorization.exists(), 'New GPU budget not authorized; CPU preparation does not grant permission'
        approval = read(authorization)
        assert approval['explicit_user_approval'] and approval['additional_GPU_seconds'] == 7200
        assert approval['plan_sha256'] == plan['identity_sha256']
    return plan, frozen


def account(phase):
    handle = read(BASE / 'evidence' / f'{phase}_job.json')
    job = str(handle['job_id']); assert job.isdigit()
    raw = subprocess.check_output(['sacct', '-j', job, '-X', '-nP',
        '--format=JobIDRaw,State,ElapsedRaw,ExitCode'], text=True, timeout=20)
    row = next(line.split('|') for line in raw.splitlines() if line.startswith(job + '|'))
    return dict(job_id=job, state=row[1], GPU_seconds=int(row[2]), exit_code=row[3], raw=raw)
