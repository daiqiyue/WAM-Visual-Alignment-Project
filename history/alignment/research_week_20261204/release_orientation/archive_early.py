"""Preserve the fitted plate readout and exact clean evaluation commands."""

from pathlib import Path
import sys

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.grasp_handoff.model import read, sha

HERE = Path(__file__).resolve().parent
W = HERE.parent


def main(fit_id,clean_id):
    fit = HERE/f'early_receiver_{fit_id}'
    clean = HERE/f'early_clean_{clean_id}'
    evidence = read(fit/'verified.json')
    control = read(clean/'verified.json')
    assert evidence['plus_inputs']==control['plus_inputs']==0 and control['clean_episodes']==14
    files = dict(control['assets'])
    for f in ('model.json','predictions.json','frame_hashes.json','validation.csv'):
        p = fit/f
        files[str(p)] = evidence['evidence'][str(p)]
    for d in (fit,clean):
        p = d/'verified.json'
        files[str(p)] = sha(p)
    for k,h in files.items():
        Path(k).relative_to(W)
        assert sha(Path(k))==h,k
    publish(W,files,'carry_and_placement_dec05',f'early_receiver_{fit_id}_shared_receipt.json')


if __name__ == '__main__':
    main(*(int(x) for x in sys.argv[1:]))
