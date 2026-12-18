"""Compare two already-fixed scores on the archived background failure stages."""

from pathlib import Path

from v33.common import sha, write
from v450_reset_camera_geometry.probe import read


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
EDGE = PROJECT/'v457_edge_gate_runtime/verified.json'
FAMILIARITY = PROJECT/'v455_instruction_matched_familiarity'
COVERAGE = PROJECT/'v445_archived_policy_coverage/completed.json'


def summarize(rows):
    return dict(cases=len(rows), edge=sum(r['edge'] for r in rows),
                dino=sum(r['dino'] for r in rows), both=sum(r['edge'] and r['dino'] for r in rows),
                neither=sum(not (r['edge'] or r['dino']) for r in rows))


def run():
    stages = read(COVERAGE)['claims']['stages']
    raw_path = FAMILIARITY/'GPU_7250499.json'
    receipt_path = FAMILIARITY/'verified.json'
    dino, receipt = read(raw_path), read(receipt_path)
    assert receipt['raw_sha256'] == sha(raw_path) and receipt['plan'] == dino['plan']
    score = receipt['scores']['later_bank']
    detector = {r['case']:r for r in dino['rows']}
    edge = read(EDGE)['rows']
    assert len(detector) == len(edge) == 140 and set(detector) == {r['case'] for r in edge}
    rows = []
    for row in edge:
        case, category = row['case'], row['category']
        archive = detector[case]
        assert all(row[k] == archive[k] for k in ('category', 'reference_task', 'instruction'))
        rows.append(dict(case=case, category=category, edge=row['active'],
                         dino=archive['scores']['later_bank'] < score['cutoff']))
    clean = [r for r in rows if r['category']=='Clean']
    background = [r for r in rows if r['category']=='Background Textures']
    failed = [dict(r,stage=stages[r['case']]) for r in background if r['case'] in stages]
    assert {r['case'] for r in failed} == set(stages) and len(failed) == 23
    assert summarize(clean)['dino'] == score['groups']['Clean']['corrected_flagged']
    assert summarize(background)['dino'] == score['groups']['Background Textures']['corrected_flagged']
    groups=dict(clean=summarize(clean), background=summarize(background), common_failure=summarize(failed))
    for stage in sorted({r['stage'] for r in failed}):
        groups[stage] = summarize([r for r in failed if r['stage']==stage])
    sources = (Path(__file__), EDGE, raw_path, receipt_path, COVERAGE)
    output = ROOT/'historical_gate_coverage.json'
    assert not output.exists()
    write(output,dict(sources={str(f):sha(f) for f in sources}, groups=groups, rows=rows,
                      failed=failed, descriptive_only=True, changed_thresholds=0, new_rollouts=0, optimizer_updates=0))
    print('HISTORICAL_GATE_COVERAGE',groups,flush=True)


if __name__ == '__main__':
    run()
