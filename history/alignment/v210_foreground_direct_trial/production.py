"""A separately recorded direct-control test despite uncertain ranking-loss change."""

from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from v33.common import SHARED,sha
from v166_clean_object_motion_readout.probe import read,slurm_done
from v207_local_foreground_continuation import production as shared


BASE=Path(__file__).resolve().parent
OUT=BASE/'production'
PLAN=OUT/'plan.json'
ASSETS=SHARED/'assets/cosmos_visual_alignment/v210_foreground_direct_trial'
ARM='clean_local_foreground_direct_trial'
EARLIER=shared.OUT/'admission.json'
EARLIER_CHAIN=shared.BASE/'scheduler_submission.json'
formal_qualification=shared.qualification


def exploratory_gate(report):
    # The original clean ranking-loss criterion must remain recorded as failed.
    assert not report['nominate_for_direct_plus']
    rank=report['episode_paired']['foreground_rank']['mean']-report['episode_paired']['native_rank']['mean']
    candidate,reference=report['action_mae'][1],report['action_mae'][0]
    early,early_reference=report['early_four_mae'][1],report['early_four_mae'][0]
    return rank>0 and candidate<=reference and early<=early_reference and report['independent_pretrain_fit_reproduced']


def qualification():
    earlier_job=read(EARLIER_CHAIN)['capacity_admission']
    slurm_done(earlier_job)
    old=read(EARLIER)
    assert old['status']=='short_validation_gate_not_met'
    assert old['evidence_sha256']==sha(shared.trial.BASE/'verified.json')
    assert not (EARLIER.parent/'submission.json').exists()
    selected,outcome=formal_qualification(gate=exploratory_gate)
    if selected:
        names=(Path(__file__),BASE/'development.py',EARLIER,EARLIER_CHAIN)
        selected['sources'].update({str(p):sha(p) for p in names})
        selected['purpose']='separate fixed direct control test; original ranking-loss rule remains unmet'
        selected['earlier_nomination_passed']=False
        selected['decision_input']='original clean short trial only'
    return selected,outcome


@contextmanager
def configuration():
    with patch.multiple(shared,BASE=BASE,OUT=OUT,PLAN=PLAN,ASSETS=ASSETS,ARM=ARM,qualification=qualification):
        yield


def main(train):
    with configuration():
        shared.train() if train else shared.admit()


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--train',action='store_true')
    main(cli.parse_args().train)
