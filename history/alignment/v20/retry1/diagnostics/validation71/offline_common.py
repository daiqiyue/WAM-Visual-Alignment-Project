"""Pure source/terminal-admission gates; safe before and after Torch imports."""
import json
from pathlib import Path
import subprocess
from .cache import HERE, ROOT, original, read

SETTINGS = ['moving_Memory', 'fixed_C0_Memory']


def completed(job):
    raw = subprocess.check_output(['sacct', '-n', '-P', '-j', job,
        '--format=JobID,State,ElapsedRaw,ExitCode'], text=True)
    row = next(r.split('|') for r in raw.splitlines() if r.split('|')[0] == job)
    assert row[1] == 'COMPLETED' and row[3] == '0:0', row
    return dict(job_id=job, state=row[1], allocated_seconds=int(row[2]))


def gate(setting):
    assert setting in SETTINGS
    plan = read(HERE / 'offline_plan.json')
    assert original.digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    for name, expected in plan['sources'].items():
        assert original.sha(ROOT / name) == expected, name
    from v20.retry1.evaluation.common import source_gate
    training, evaluation = source_gate()  # Already proven compatible with loaded Torch.
    assert training['identity_sha256'] == plan['training_plan_sha256']
    assert evaluation['identity_sha256'] == plan['evaluation_source_sha256']
    optical = read(HERE / 'optical_cache_admission.json')
    assert optical['passed'] and optical['windows'] == 142
    completed(optical['CPU_job'])
    assert read(HERE / 'optical_lookup_future_independence.json')['passed']
    expected = next(e for e in read(HERE / 'validation_protocol.json')['endpoints'] if e['setting'] == setting)
    if setting == SETTINGS[0]:
        from v16.evaluation.common import admitted_models
    else:
        from v20.retry1.evaluation.common import admitted_models
    model = next(m for m in admitted_models() if m['mode'] == 'native_official_memory')
    assert model['step'] == 5000 and model['training_seed'] == 0
    assert Path(model['checkpoint']).resolve() == Path(expected['checkpoint']).resolve()
    if expected['sha256'] is not None:
        assert model['sha256'] == expected['sha256']
    assert original.sha(model['checkpoint']) == model['sha256']
    metrics = Path(model['checkpoint']).parent / 'validation_05000.json'
    assert metrics.exists()
    if setting == SETTINGS[1]:
        proof = read(HERE.parents[1] / 'full_native_official_memory_admission.json')
        assert proof['passed'] and proof['plan_sha256'] == training['identity_sha256']
        assert proof['CPU_job'] == expected['required_actual_CPU_admission']
        completed(proof['CPU_job'])
    return plan, model, metrics


def output(setting):
    return HERE / 'offline_outputs' / setting / 'attempt0'
