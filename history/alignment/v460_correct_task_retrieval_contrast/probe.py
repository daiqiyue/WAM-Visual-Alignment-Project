"""Test which part of corrected-task patch retrieval is usable by the controller."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from v33.common import digest, sha, write
from v441_retrieval_control_contrast import analyze as contrast
from v459_instruction_matched_patch_retrieval import probe as retrieval


ROOT = Path(__file__).resolve().parent
PLAN = ROOT/'plan.json'
COVERAGE = ROOT.parent/'v445_archived_policy_coverage/completed.json'
CALIBRATION = contrast.ROOT/'completed.json'
TRANSFER = retrieval.ROOT/'verified.json'
read = contrast.read


def freeze():
    assert not PLAN.exists() and not TRANSFER.exists()
    contrast.fixture()
    transfer = retrieval.checked()
    stages = read(COVERAGE)['claims']['stages']
    assert len(stages)==23 and stages.keys() <= transfer['expected_cases'].keys()
    calibrate = read(CALIBRATION)
    assert calibrate['plan_sha256']==sha(contrast.PLAN) and calibrate['updates']==calibrate['scored_rollouts']==0
    sources = (Path(__file__), Path(contrast.__file__), retrieval.PLAN, retrieval.HISTORY, COVERAGE,
               CALIBRATION, contrast.PLAN, retrieval.prior.slots.parent.OLD_ACTIONS)
    p = dict(transfer=transfer['identity_sha256'], common_background_failures=stages,
             clean_partition=read(contrast.PLAN)['clean_episode_partition'],
             old_clean_calibrated_threshold=calibrate['cutoff'],
             sources={str(f):sha(f) for f in sources}, updates=0, plus_fit_inputs=0, new_rollouts=0,
             design='Keep the v441 decomposition and phase trigger on the corrected-task v459 outputs. Add the locked v445 common failures as a descriptive subgroup.',
             metrics='Original clean held and paired background translation/rotation RMS, phase coverage, physical bounds, native gripper disagreement; keep both original leads.',
             phase_trigger='Original clean DINO cutoff plus native action chunk predicts three consecutive closed commands after an open first command. Native gripper unchanged.',
             intervention='Native pose plus half the matched-minus-shifted pose, or full matched/shifted pose at the same trigger. Compare to shared change and original native.',
             no_outcome_based_selection=True)
    p['identity'] = digest(p)
    write(PLAN,p)
    print('CORRECT_TASK_RETRIEVAL_CONTRAST_LOCKED',p['identity'],flush=True)


def measure(row, target, threshold):
    unfamiliar = row['match_similarities'][0] < threshold
    record = contrast.evaluate(row,target,unfamiliar)
    choices, _, _ = contrast.interventions(row['blocks'],unfamiliar)
    native = choices['native']
    active = unfamiliar and record['native_pending_close']
    y = np.asarray(target,dtype=np.float64)
    transferred = {}
    for arm in ('matched_patch','shifted_patch','difference_pose'):
        candidate = choices[arm] if arm == 'difference_pose' else np.asarray(row['blocks'][arm],dtype=np.float64)
        x = candidate if active else native
        error = x[:4,:6] - y[:4,:6]
        transferred[arm] = dict(xyz=float(np.sqrt(np.mean(error[:,:3]**2))),
                                rotation=float(np.sqrt(np.mean(error[:,3:]**2))),
                                unit_bound_violation=bool(np.any(np.abs(x[:,:6])>1.)))
    return dict(**record,phase_trigger=active,phase=transferred)


def summarize(rows):
    summary = contrast.summarize(rows)
    phase = {}
    for arm in ('matched_patch','shifted_patch','difference_pose'):
        values = {}
        for metric in ('xyz','rotation'):
            delta = [r['phase'][arm][metric]-r['rms']['native'][metric] for r in rows]
            values[metric] = dict(mean=float(np.mean([r['phase'][arm][metric] for r in rows])),
                                  mean_delta=float(np.mean(delta)),better=sum(d < -1e-12 for d in delta),
                                  worse=sum(d > 1e-12 for d in delta))
        phase[arm] = dict(**values,outside_unit=sum(r['phase'][arm]['unit_bound_violation'] for r in rows))
    return dict(**summary,triggered=sum(r['phase_trigger'] for r in rows),phase_selective=phase)


def analyze():
    p = read(PLAN)
    assert p['identity']==digest({k:v for k,v in p.items() if k!='identity'})
    assert all(sha(f)==h for f,h in p['sources'].items())
    audit, historical = read(TRANSFER), read(retrieval.HISTORY)
    assert audit['plan']==p['transfer'] and audit['held_clean_rows_exact']==20
    assert audit['new_rollouts']==audit['optimizer_updates']==audit['plus_fit_inputs']==0
    assert all(sha(f)==h for f,h in audit['sources'].items())
    original = read(retrieval.prior.slots.parent.OLD_ACTIONS)['rows']
    threshold = p['old_clean_calibrated_threshold']
    clean = [dict(episode=r['episode'],**measure(r,r['demonstrated'],threshold)) for r in historical['clean']]
    calibration = {r['calibration'] for r in p['clean_partition'].values()}
    independent = {r['independent'] for r in p['clean_partition'].values()}
    assert len(calibration)==len(independent)==10 and calibration.isdisjoint(independent)
    assert {r['episode'] for r in clean}==calibration|independent and len(clean)==20
    group = dict(clean_held=clean, clean_calibration=[r for r in clean if r['episode'] in calibration],
                 clean_independent=[r for r in clean if r['episode'] in independent])
    for lead in (32,16):
        selected, common = [], []
        for key, row in audit['rows'].items():
            if row['lead'] != lead:
                continue
            case = key.rsplit(':',1)[0]
            record = dict(case=case,**measure(row,original[key]['blocks']['clean'],threshold))
            selected.append(record)
            if case in p['common_background_failures']:
                common.append(dict(record,stage=p['common_background_failures'][case]))
        group[f'background_{lead}'] = selected
        group[f'common_failure_{lead}'] = common
        assert len(selected)==40 and len(common)==23
    summary = {name:summarize(rows) for name,rows in group.items()}
    output = ROOT/'verified.json'
    assert not output.exists()
    write(output,dict(plan=p['identity'],transfer=sha(TRANSFER),summaries=summary,rows=group,
                      optimizer_updates=0,new_rollouts=0,plus_fit_inputs=0))
    for cohort,stats in summary.items():
        names = ('native','matched_pose','common_pose','difference_pose')
        print(cohort,'n',stats['n'],'triggered',stats['triggered'],
              {k:round(stats['metrics'][k]['rms']['xyz']['mean'],6) for k in names},
              {k:round(v['xyz']['mean'],6) for k,v in stats['phase_selective'].items()},flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','analyze'))
    {'freeze':freeze,'analyze':analyze}[cli.parse_args().stage]()
