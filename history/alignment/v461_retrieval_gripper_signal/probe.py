"""Measure which gripper decisions improve after instruction-matched retrieval."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from v33.common import digest, sha, write
from v441_retrieval_control_contrast import analyze as phase


ROOT = Path(__file__).resolve().parent
ALIGN = ROOT.parent
PLAN = ROOT/'plan.json'
TRANSFER = ALIGN/'v459_instruction_matched_patch_retrieval/verified.json'
HELD = ALIGN/'v440_clean_patch_memory_retrieval/verified.json'
STAGES = ALIGN/'v445_archived_policy_coverage/completed.json'
read = phase.read


def freeze():
    assert not PLAN.exists()
    result = read(TRANSFER)
    assert result['held_clean_rows_exact']==20 and len(result['rows'])==80
    stages = read(STAGES)['claims']['stages']
    assert len(stages)==23
    calibrated = read(phase.ROOT/'completed.json')
    assert calibrated['plan_sha256']==sha(phase.PLAN)
    sources = (Path(__file__),Path(phase.__file__),TRANSFER,HELD,STAGES,phase.ARCHIVE,phase.PLAN,phase.ROOT/'completed.json')
    plan = dict(sources={str(f):sha(f) for f in sources},common_cases=stages,
                clean_reference_threshold=calibrated['cutoff'],
                calibration_episodes=[r['calibration'] for r in read(phase.PLAN)['clean_episode_partition'].values()],
                candidate='Apply gripper lane only. Preserve all native translation and rotation commands. No new action is executed.',
                criteria='Frozen clean-only low similarity threshold and sustained native closing sequence as in v441.',
                comparisons='Full matched, full shifted, common same decision and matched-only difference, with identical phase trigger. Include unconditional matched and shifted for context.',
                scoring='Corrected and damaged gripper commands, closure direction, net task coverage and formerly universal-failure subset. Targets enter scoring only.',
                hypothesis='Exploratory dev analysis motivated by the independently audited v459 aggregate gripper disagreement.',
                optimizer_updates=0,new_rollouts=0,plus_fit_inputs=0)
    plan['identity']=digest(plan)
    write(PLAN,plan)
    print('PATCH_RETRIEVAL_GRIPPER_SIGNAL_LOCKED',plan['identity'],flush=True)


def grip(block):
    assert len(block)==8 and all(len(cmd)==7 for cmd in block)
    return [cmd[6] < .5 for cmd in block]


def measure(row, truth, threshold):
    n,m,s = (grip(row['blocks'][arm]) for arm in ('native','matched_patch','shifted_patch'))
    phase_active = row['match_similarities'][0] < threshold and not n[0] and any(all(n[i:i+3]) for i in range(1,5))
    y = grip(truth)
    common = [b if b==c else a for a,b,c in zip(n,m,s,strict=True)]
    distinct = [b if b!=c else a for a,b,c in zip(n,m,s,strict=True)]
    assert all((a!=b)+(a!=c)==(a!=d) for a,b,c,d in zip(n,common,distinct,m,strict=True))
    alternate=dict(matched_always=m,shifted_always=s,matched_in_phase=m,shifted_in_phase=s,
                   native=n,agreement_in_phase=common,matched_only_in_phase=distinct)
    metrics={}
    for name,commands in alternate.items():
        if name.endswith('_in_phase') and not phase_active:
            commands=n
        changed=[(before,after,target) for before,after,target in zip(n,commands,y,strict=True) if before!=after]
        metrics[name]=dict(disagree=sum(a!=b for a,b in zip(commands,y,strict=True)),
                           corrected=sum(after==target for _,after,target in changed),
                           damaged=sum(after!=target for _,after,target in changed),
                           newly_close=sum(after for _,after,_ in changed),newly_open=sum(not after for _,after,_ in changed),
                           schedule=commands)
        assert metrics[name]['disagree'] == sum(a!=b for a,b in zip(n,y,strict=True))-metrics[name]['corrected']+metrics[name]['damaged']
    return dict(task=row['task'],phase_active=phase_active,clean_target=y,arms=metrics)


def summarize(rows):
    arms={}
    for name in rows[0]['arms']:
        selected=[row['arms'][name] for row in rows]
        total=Counter()
        for row in selected:
            total.update({k:v for k,v in row.items() if k!='schedule'})
        arms[name]=dict(**total,better_cases=sum(r['arms'][name]['disagree'] < r['arms']['native']['disagree'] for r in rows),
                        worse_cases=sum(r['arms'][name]['disagree'] > r['arms']['native']['disagree'] for r in rows))
    return dict(cases=len(rows),triggered=sum(r['phase_active'] for r in rows),arms=arms)


def analyze():
    p = read(PLAN)
    assert p['identity']==digest({k:v for k,v in p.items() if k!='identity'})
    assert all(sha(f)==h for f,h in p['sources'].items())
    result, history, archive = read(TRANSFER),read(HELD),read(phase.ARCHIVE)['rows']
    assert result['held_clean_rows_exact']==20 and set(result['rows'])==set(archive)
    cutoff=p['clean_reference_threshold']
    clean=[dict(episode=r['episode'],**measure(r,r['demonstrated'],cutoff)) for r in history['clean']]
    groups=dict(clean_all=clean,clean_independent=[r for r in clean if r['episode'] not in p['calibration_episodes']])
    assert len(groups['clean_independent'])==10
    for lead in (32,16):
        rows=[dict(case=key.rsplit(':',1)[0],**measure(r,archive[key]['blocks']['clean'],cutoff))
              for key,r in result['rows'].items() if r['lead']==lead]
        common=[r for r in rows if r['case'] in p['common_cases']]
        assert len(rows)==40 and len(common)==23
        groups[f'background_{lead}']=rows
        groups[f'common_failure_{lead}']=common
    summary={name:summarize(rows) for name,rows in groups.items()}
    target=ROOT/'verified.json'
    assert not target.exists()
    write(target,dict(plan=p['identity'],summary=summary,rows=groups,optimizer_updates=0,new_rollouts=0,plus_fit_inputs=0))
    for group,m in summary.items():
        print(group,m['triggered'],{k:(v['disagree'],v['corrected'],v['damaged']) for k,v in m['arms'].items()},flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','analyze'))
    {'freeze':freeze,'analyze':analyze}[cli.parse_args().stage]()
