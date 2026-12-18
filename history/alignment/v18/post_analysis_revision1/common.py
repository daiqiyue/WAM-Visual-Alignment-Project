"""A separate read-only analysis lock; never changes training/evaluation sources."""
from pathlib import Path
from v18.evaluation.common import ROOT, BASE, source_gate, read, sha, digest

HERE = Path(__file__).resolve().parent
ORDER = ['native_official_aug', 'native_official_memory', 'native_theia_current', 'native_memory_theia_current']
LABELS = ['Augmentation only', '+ Memory', '+ Theia', '+ Memory + Theia']
COLORS = ['#4b6b8a', '#df9c39', '#48a48a', '#ae6aa5']
GROUPS = ['Clean', 'OOD', 'Light', 'Background', 'Sensor']


def gate():
    training, evaluation = source_gate()
    plan = read(HERE / 'plan.json')
    assert digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    assert plan['evaluation_source_sha256'] == evaluation['identity_sha256']
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    return training, evaluation, plan
