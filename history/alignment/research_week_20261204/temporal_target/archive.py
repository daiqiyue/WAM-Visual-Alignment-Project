"""Publish completed visual readout weights and physical diagnoses."""

from pathlib import Path
import sys

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.grasp_handoff.model import read, sha

HERE=Path(__file__).resolve().parent
W=HERE.parent


def main(fit,mug):
    report=fit/'verified.json'
    data=read(report)
    assert data['plus_inputs']==0 and data['train']==308 and data['validation']==70
    keys={'weights.json':'weights','cases.csv':'cases','raw_frame_fingerprints.json':'rgb_proof'}
    if 'validation_coordinates' in data:
        keys['validation_coordinates.json']='validation_coordinates'
    files={str(fit/file):data[key] for file,key in keys.items()}
    target=W/'pregrasp_alignment/target_only_7575880'
    assert sha(target/'cases.csv')==read(target/'verified.json')['cases']
    orientation=W/'release_orientation/run_7575950/verified.json'
    checked=read(orientation)
    assert checked['archived_cases']==40 and checked['train_late_samples']==799
    assert read(mug/'verified.json')['new_policy_rollouts']==0 and len(read(mug/'verified.json')['rows'])==12
    register=HERE/'registered_7576001/verified.json'
    rows=[report,register,mug/'verified.json',orientation,target/'cases.csv',target/'verified.json',
          W/'release_orientation/mug_followup_7576037/verified.json']
    files.update({str(p):sha(p) for p in rows})
    files.update({str((W.parents[1]/path).absolute()): h
                  for path,h in checked['train_proofs'].items()})
    files.update(read(register)['assets'])
    for path,h in files.items():
        Path(path).relative_to(W)
        assert sha(Path(path))==h,path
    publish(W,files,'carry_and_placement_dec05','temporal_target_shared_receipt.json')


if __name__=='__main__':
    main(*(Path(s).resolve() for s in sys.argv[1:]))
