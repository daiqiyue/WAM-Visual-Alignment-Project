"""Frozen read-only probe, separate from the v19 training/evaluation sources."""
import json
from pathlib import Path
from v19.training_common import ROOT, load_plan, digest, read
from v19.teacher_contract import sha, allocation

HERE = Path(__file__).resolve().parent


def gate():
    training = load_plan()
    plan = read(HERE / 'plan.json')
    assert digest({k: v for k, v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    assert plan['training_plan_sha256'] == training['identity_sha256']
    assert plan['checkpoint_step'] == 3500 and plan['optimizer_updates'] == plan['rollouts'] == 0
    assert sha(plan['checkpoint']) == plan['checkpoint_sha256']
    for name, expected in plan['sources'].items():
        assert sha(ROOT / name) == expected, name
    return plan, training

