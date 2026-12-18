"""Same E565 policy/cases; preserve completed cases, recover terminal infra slots."""
from pathlib import Path
from v21.common import ROOT, read, sha, digest, checked
from v21.evaluation.common import source_gate, selected_plan, shard_out

HERE = Path(__file__).resolve().parent
SLOTS = [('native_official_aug', 3, '6920460'), ('native_official_memory', 0, '6920461')]


def gate():
    plan = checked(HERE / 'plan.json')
    training, evaluation = source_gate()
    assert plan['training_plan_sha256'] == training['identity_sha256']
    assert plan['original_policy_source_sha256'] == evaluation['identity_sha256']
    assert plan['selection'] == 'Only original terminal infrastructure-error slots; keep every completed outcome regardless of success'
    for slot in plan['slots']:
        for row in slot['preserved_artifacts']:
            assert sha(row['path']) == row['sha256'], row['path']
    return plan


def role(mode, shard):
    plan = gate()
    return plan, next(r for r in plan['slots'] if r['mode'] == mode and r['shard'] == shard)
