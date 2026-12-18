from pathlib import Path
from v29.evaluation.common import ROOT, BASE, EV as EVALUATION, MODE, read, sha, digest, completed, source_gate, admitted_model
from v21.common import checked

HERE = Path(__file__).resolve().parent
EV = HERE / 'evidence'


def gate():
    contract = checked(EV / 'source_contract.json')
    training, _, source = source_gate()
    assert contract['training_plan_sha256'] == training['identity_sha256']
    assert contract['evaluation_source_sha256'] == source['identity_sha256']
    return contract
