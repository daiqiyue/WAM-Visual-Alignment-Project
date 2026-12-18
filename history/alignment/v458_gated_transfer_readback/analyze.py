"""Pair the frozen representation correction with the locked first-observation gate."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, median

from v33.common import digest, sha, write
from v450_reset_camera_geometry.probe import read


ROOT = Path(__file__).resolve().parent
TRANSFER = ROOT.parent/'v452_envelope_ood_transfer'
GATE = ROOT.parent/'v457_edge_gate_runtime/verified.json'
PLAN = ROOT/'plan.json'
ARMS = ('native', 'envelope', 'equal_norm_center')
METRICS = ('xyz', 'rotation', 'grip_disagree')


def freeze():
    assert not PLAN.exists() and not (TRANSFER/'verified.json').exists()
    source = read(TRANSFER/'plan.json')
    gate = read(GATE)
    cases = set(source['parts']['0'] + source['parts']['1'])
    background = [row for row in gate['rows'] if row['category']=='Background Textures']
    assert len(cases) == len(background) == 40 and {r['case'] for r in background} == cases
    assert gate['counts']['Clean'] == 0
    plan = dict(transfer=source['identity_sha256'], leads=source['leads'],
                gate={r['case']:r['active'] for r in background},
                sources={str(f):sha(f) for f in (Path(__file__), TRANSFER/'plan.json', GATE)},
                primary='Paired difference in four-step XYZ RMS on 40 background cases; compare correction and equal-norm direction independently at each lead.',
                secondary='Same comparison on locked gate-on and gate-off groups, eight-step gripper disagreement, rotation, actual BF16 edit magnitude, and per-task mean XYZ differences.',
                interpretation='The gate is unchanged. A gated score combines the measured edit when active and native otherwise. All comparisons stay at archived observations.',
                no_fit=True, optimizer_updates=0, new_rollouts=0)
    assert sum(plan['gate'].values()) == 19
    plan['identity'] = digest(plan)
    write(PLAN, plan)
    print('GATED_TRANSFER_READBACK_LOCKED', plan['identity'], flush=True)


def comparisons(rows):
    assert rows
    outcomes = {m:{} for m in METRICS}
    for metric in METRICS:
        for arm in ARMS[1:]:
            pairs = [(row['metrics'][arm][metric], row['metrics']['native'][metric]) for row in rows]
            changes = [candidate - native for candidate,native in pairs]
            outcomes[metric][arm] = dict(mean_native=mean(native for _,native in pairs),
                                         mean_candidate=mean(candidate for candidate,_ in pairs),
                                         mean_delta=mean(changes), improved=sum(v<0 for v in changes),
                                         worsened=sum(v>0 for v in changes))
    return outcomes


def analyze():
    plan = read(PLAN)
    assert plan['identity'] == digest({k:v for k,v in plan.items() if k!='identity'})
    assert all(sha(f)==h for f,h in plan['sources'].items())
    source = TRANSFER/'verified.json'
    data = read(source)
    assert data['plan'] == plan['transfer'] and data['new_rollouts'] == data['updates'] == 0
    assert all(sha(f)==h for f,h in data['sources'].items())
    assert set(data['rows']) == {f'{c}:{lead}' for c in plan['gate'] for lead in plan['leads']}
    summaries = {}
    for lead in plan['leads']:
        group = [dict(row,case=case,active=active) for case,active in plan['gate'].items()
                 for row in (data['rows'][f'{case}:{lead}'],)]
        assert all(r['lead']==lead for r in group)
        active = [r for r in group if r['active']]
        inactive = [r for r in group if not r['active']]
        routed = [r if r['active'] else dict(r,metrics=dict.fromkeys(ARMS,r['metrics']['native'])) for r in group]
        effects = {name:comparisons(rows) for name,rows in (('always_edit',group),('gate_on',active),
                                                           ('gate_off',inactive),('fixed_routed',routed))}
        task_effect = {}
        for task in range(10):
            rows = [r for r in group if r['task']==task]
            assert len(rows)==4
            task_effect[task] = comparisons(rows)['xyz']
        norm_ratio = [r['diagnostics']['center_rms']/r['diagnostics']['envelope_rms'] for r in group
                      if r['diagnostics']['envelope_rms'] > 0]
        summaries[lead] = dict(groups=dict(total=len(group),gate_on=len(active),gate_off=len(inactive)),
                               effects=effects,task_xyz=task_effect,median_center_over_envelope=median(norm_ratio) if norm_ratio else None,
                               changed_bf16=sum(any(r['diagnostics']['edited_elements']) for r in group))
    output = ROOT/'verified.json'
    assert not output.exists()
    write(output,dict(plan=plan['identity'],source=sha(source),summaries=summaries,updates=0,new_rollouts=0))
    for lead,result in summaries.items():
        print('FROZEN_GATE_READBACK',lead,result['groups'],
              {name:row['xyz'] for name,row in result['effects'].items()},flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','analyze'))
    {'freeze':freeze,'analyze':analyze}[cli.parse_args().stage]()
