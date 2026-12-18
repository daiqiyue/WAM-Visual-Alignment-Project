"""Archive completed paired screens and diagnostic numbers under the team cap."""

import sys
from pathlib import Path

from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.grasp_handoff.model import read, sha

HERE=Path(__file__).resolve().parent


def main(endpoint,mix):
    older=HERE/'error_7575520'
    splice=HERE/'moka_splice_7575578/verified.json'
    result1=endpoint/'verified.json'
    result2=mix/'verified.json'
    assert read(result1)['completed_clean_replays']==280
    assert sha(endpoint/'cases.csv')==read(result1)['cases']
    assert sha(mix/'cases.csv')==read(result2)['cases']
    assert read(older/'verified.json')['archived_rollouts']==40 and read(splice)['new_scored_rollouts']==0
    raw=sorted(endpoint.glob('task_*/verified.json'))+sorted(mix.glob('task_*/verified.json'))
    assert len(raw)==20
    files=[result1,result2,endpoint/'cases.csv',mix/'cases.csv',older/'verified.json',
           older/'grasp_error_components.png',older/'grasp_error_components.pdf',splice,*raw]
    publish(HERE.parent,{str(p):sha(p) for p in files},'carry_and_placement_dec05',
            'pregrasp_alignment_shared_receipt.json')


if __name__=='__main__':
    main(*(Path(p).resolve() for p in sys.argv[1:]))
