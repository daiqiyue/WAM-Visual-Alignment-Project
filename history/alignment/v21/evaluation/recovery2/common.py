"""Canonical-input correction; original completed noncanonical records retained."""
from pathlib import Path
from v21.common import ROOT, read, sha, digest, checked
from v21.evaluation.common import source_gate, selected_plan, shard_out

HERE = Path(__file__).resolve().parent


def gate():
    plan = checked(HERE / 'plan.json')
    training, evaluation = source_gate()
    assert plan['training_plan_sha256'] == training['identity_sha256']
    assert plan['evaluation_source_sha256'] == evaluation['identity_sha256']
    for row in plan['preserved_artifacts']:
        assert sha(row['path']) == row['sha256'], row['path']
    return plan


def case_out(slot):
    return HERE / 'outputs/sharded_eval5000_attempt0' / slot['mode'] / 'seed0' / f"shard{slot['shard']:02d}"
