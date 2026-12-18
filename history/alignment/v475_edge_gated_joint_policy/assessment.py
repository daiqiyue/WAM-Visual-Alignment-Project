"""Keep first-frame coverage and audited closed-loop case comparisons separate."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from v33.common import sha,write
from v470_geometric_action_correction import analyze
from v472_joint_geometric_readout import compare as reader

from . import evaluate as e


def setup():
    p=e.checked()
    hard=set(e.read(analyze.HISTORY)['synopsis']['Background Textures']['failed_all'])
    decisions={k['case']:k['active'] for k in e.read(e.RECEIPT)['rows']}
    case_ids=p['cohorts']['1']+p['cohorts']['2']
    assert len(hard)==23 and hard < set(case_ids)
    assert sum(decisions[cid] for cid in case_ids)==19
    return p,case_ids,hard,decisions


def coverage():
    p,cases,hard,gate=setup()
    source=reader.ROOT/'matched_reader_comparison.json'
    frozen=e.read(source)
    assert frozen['fixed_state_only'] and frozen['optimizer_updates']==0
    assert all(sha(f)==h for f,h in frozen['sources'].items())
    out={}
    for lead in (32,16):
        by_case={r['case']:r for r in frozen['rows'] if r['lead']==lead}
        assert set(by_case)==set(cases)
        for group,names in (('all',cases),('common_failure',sorted(hard))):
            for active in (False,True):
                rows=[by_case[c] for c in names if gate[c]==active]
                suffix='active' if active else 'inactive'
                scores={arm:float(np.mean([r['rms'][arm] for r in rows])) for arm in ('native','joint','joint_shifted')}
                out[f'{lead}_{group}_{suffix}']=dict(n=len(rows),rms=scores,
                    joint_better=sum(r['rms']['joint']<r['rms']['native'] for r in rows))
    path=e.ROOT/'first_gate_fixed_state_coverage.json'
    assert not path.exists()
    write(path,dict(plan=p['identity_sha256'],sources={str(f):sha(f) for f in (source,e.RECEIPT,analyze.HISTORY)},
                    summary=out,scope='Archived matched states scored on full geometric reader, then grouped by independent gate.',
                    new_rollouts=0,optimizer_updates=0))
    print('JOINT_FIRST_GATE_FIXED_STATE_COVERAGE',out,flush=True)


def closedloop():
    p,cases,hard,archived=setup()
    source=e.ROOT/'verified_background.json'
    previous=e.ROOT/'verified_clean.json'
    receipt=e.ROOT/'background_audit_receipt.json'
    live,clean=e.read(source),e.read(previous)
    verified=e.read(receipt)
    assert verified['output_sha256']==sha(source)
    assert sha(verified['source'])==verified['source_sha256']
    assert live['plan']==clean['plan']==p['identity_sha256']
    assert live['optimizer_updates']==0 and set(live['rows'])==set(cases)
    assert all(sha(f)==h for doc in (live,clean) for f,h in doc['sources'].items())
    data=live['rows']; out={}
    gate={case:row[e.ARMS[0]]['gate_active'] for case,row in data.items()}
    for scope,case_ids in (('all',cases),('triggered',[c for c in cases if gate[c]]),
                           ('not_triggered',[c for c in cases if not gate[c]]),
                           ('common_failures',sorted(hard))):
        group=[data[c] for c in case_ids]
        summaries={key:sum(r[key] for r in group) for key in ('native','v398')}
        current={key:sum(r[key]['success'] for r in group) for key in e.ARMS}
        pairs={}
        for arm,baseline in (('task_region','native'),('shifted_region','native'),('task_region','shifted_region')):
            triples=[(key,row[arm]['success'],row['native'] if baseline=='native' else row[baseline]['success'])
                     for key,row in zip(case_ids,group,strict=True)]
            pairs[f'{arm}_vs_{baseline}']=dict(gains=[c for c,a,b in triples if a and not b],losses=[c for c,a,b in triples if b and not a])
        out[scope]=dict(cases=len(group),triggered=sum(gate[c] for c in case_ids),totals={**summaries,**current},paired=pairs)
    for case,row in data.items():
        assert all(row[arm]['gate_active']==gate[case] for arm in e.ARMS)
        if not gate[case]:
            assert row['native']==row['task_region']['success']==row['shifted_region']['success']
    errors={scope:max(abs(v) for row in doc['rows'].values() for arm in e.ARMS for v in row[arm]['score_delta'].values())
            for scope,doc in (('background',live),('clean',clean))}
    path=e.ROOT/'control_comparison.json'
    assert not path.exists()
    write(path,dict(plan=p['identity_sha256'],sources={str(f):sha(f) for f in (Path(__file__),source,previous,receipt,e.RECEIPT,analyze.HISTORY)},
                    scopes=out,clean=clean['totals'],same_gate_decisions_between_arms=True,
                    disagreements_with_legacy_archive=[case for case in cases if gate[case]!=archived[case]],
                    observed_score_drift_max=errors,optimizer_updates=0))
    print('EDGE_GATED_CONTROL_COMPARISON',out,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('coverage','closedloop'))
    {'coverage':coverage,'closedloop':closedloop}[cli.parse_args().stage]()
