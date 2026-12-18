"""Analysis-only JSON type correction, no policy/training/protocol changes."""
from pathlib import Path
from v21.common import ROOT, read, sha, checked

HERE = Path(__file__).resolve().parent


def gate():
    plan = checked(HERE / 'plan.json')
    from v21.evaluation.common import source_gate
    _, evaluation = source_gate()
    assert plan['original_evaluation_source_sha256'] == evaluation['identity_sha256']
    assert plan['new_rollouts'] == plan['new_training_updates'] == 0
    assert plan['only_change'] == 'Cast numpy.bool_ priority flag to builtin bool for JSON; identical numerical rule'
    return plan
