"""Independently verify decision identity, threshold arithmetic, and executed trajectories."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from v33.common import sha

from . import evaluate as e


def witness(arm,row,reference,field):
    folder,old=(Path(r['metadata']).parent for r in (row,reference))
    receipt=folder/'joint_gate.json'
    actual=e.read(receipt)
    known=next(r for r in e.read(e.RECEIPT)['rows'] if r['case']==row['case_id'])
    for key in ('instruction','reference_task','active'):
        assert actual[key]==known[key]
    threshold=e.read(e.gate.reference.CAL)['threshold']
    for note in (actual,known):
        scores=np.asarray([note['exterior'],note['wrist']],dtype=np.float64)
        assert np.isfinite(scores).all() and (abs(scores)<=1.000001).all()
        assert note['weakest']==float(scores.min()) and note['active']==(note['weakest']<threshold)

    result=e.WITNESS(arm,row,reference,field if actual['active'] else e.IdentityCue())
    if not actual['active']:
        np.testing.assert_array_equal(np.load(folder/'actions.npy',allow_pickle=False),np.load(old/'actions.npy',allow_pickle=False))
        assert result['success']==bool(reference['success'])
    drift={view:actual[view]-known[view] for view in ('exterior','wrist','weakest')}
    return dict(**result,gate_active=bool(actual['active']),gate_sha256=sha(receipt),score_delta=drift,
                observed_threshold_margin=float(actual['weakest']-threshold))


def run(scope):
    with patch.object(e,'witness',witness):
        e.run('compare',scope=scope)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('scope',choices=('clean','background'))
    run(cli.parse_args().scope)
