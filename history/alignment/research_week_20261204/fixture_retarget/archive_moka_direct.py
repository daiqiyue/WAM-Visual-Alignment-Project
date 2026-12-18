"""Put scored task-specific action assets under the shared storage guard."""

from pathlib import Path
from research_week_20261204.grasp_handoff.archive import publish
from research_week_20261204.grasp_handoff.model import read, sha

HERE=Path(__file__).resolve().parent


def main():
    folder=HERE/'moka_direct_results'
    verification=folder/'verified.json'
    table=folder/'cases.csv'
    result=read(verification)
    assert sha(table)==result['cases']
    assert result['new_scored_rollouts']==3 and len(result['assets'])==6
    files=dict(result['assets'])
    files.update({str(p):sha(p) for p in (verification,table)})
    publish(HERE.parent,files,'carry_and_placement_dec05','moka_direct_shared_receipt.json')


if __name__=='__main__':
    main()
