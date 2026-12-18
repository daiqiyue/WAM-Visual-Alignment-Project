"""Publish only newly executed direct actions and the small orientation readout."""
from pathlib import Path

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.grasp_handoff.model import read, sha

HERE = Path(__file__).resolve().parent
W = HERE.parent


def archive():
    results=HERE/'direct_results'
    main=read(results/'verified.json')
    files=dict(main['assets'])
    assert len(files)==2*main['new_distinct_rollouts']
    assert sha(results/'paired_cases.csv')==main['paired_cases']
    files[str(results/'paired_cases.csv')]=main['paired_cases']
    angle=W/'grasp_pose_variation/GPU_7573736'
    q=read(angle/'verified.json')
    assert q['roles']==1 and q['validation_angles']==8
    files.update(q['sources'])
    publish(W, files, 'scene_relation_and_yaw_dec05', 'grasp_retrieval_shared_receipt.json')


if __name__=='__main__':
    archive()
