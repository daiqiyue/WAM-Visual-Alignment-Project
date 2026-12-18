"""Compare actual gripper command timing in archived, paired clean and Plus rollouts."""

import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from v33.common import ROOT, now, sha, write


BASE = Path(__file__).resolve().parent
ALIGNMENT = ROOT / 'alignment'
PAIRING = ALIGNMENT / 'v116_view_intervention/results/first_actions.csv'
OVERLAP = ALIGNMENT / 'v129_motion_correspondence/archived_closedloop_failure_overlap.json'
SOURCES = {'native_5k': ALIGNMENT / 'v100_native_relation_evaluation/full_results/rollouts.csv',
           'native_20k': ALIGNMENT / 'v110_key_selected_evaluation/full_results/rollouts.csv'}
EARLY_MARGIN = 30
MIN_CLOSED = 4


def read(path):
    return json.loads(Path(path).read_text())


def command_segments(signal):
    changes = np.flatnonzero(np.diff(np.r_[0, signal.astype(np.int8), 0]))
    return [(int(start), int(end)) for start, end in changes.reshape(-1, 2) if end-start>=MIN_CLOSED]


def trial(row):
    meta_path = Path(row['metadata'])
    dst = meta_path.parent
    meta = read(meta_path)
    assert sha(meta_path)==row['metadata_sha256'] and meta['status']=='completed' and not meta['exceptions']
    assert bool(int(row['success']))==meta['success'] and int(row['steps'])==meta['steps']
    actions = dst/'actions.npy'
    assert sha(actions)==row['executed_action_array_sha256']
    values = np.load(actions, allow_pickle=False)
    assert values.shape==(meta['steps'], 7) and np.isfinite(values).all() and np.isin(values[:, 6], [-1,1]).all()
    guard = read(dst/'canonical_start_guard.json')
    assert guard['passed'] and read(dst/'reset.json')['RNG_seed']==int(row['policy_seed'])==7
    trace = command_segments(values[:, 6] > 0)
    return dict(first_closed=trace[0][0]+1 if trace else None, closed_runs=len(trace),
                last_closed=trace[-1][0]+1 if trace else None, commands_closed=int(np.count_nonzero(values[:, 6]>0)),
                tail_120_translation_RMS=float(np.sqrt(np.mean(values[-120:,:3]**2))),
                start=(guard['actual']['post_warmup_simulator_state_sha256'],
                       guard['actual']['proprio_sha256'], meta['init_state_id'], guard['actual']['instruction']),
                action_sha256=row['executed_action_array_sha256'], steps=meta['steps'], success=meta['success'])


def run():
    with PAIRING.open(newline='') as source:
        pairs = list(csv.DictReader(source))
    assert len(pairs)==len({r['case_id'] for r in pairs})==120
    overlap = read(OVERLAP)['results']['all']['failed_by_all_ids']
    output = []
    for arm, path in SOURCES.items():
        with path.open(newline='') as source:
            actual = {r['case_id']:r for r in csv.DictReader(source) if r['arm']=='none'}
        assert len(actual)==140 and len({r['checkpoint_sha256'] for r in actual.values()})==1
        records = {cid:trial(row) for cid,row in actual.items()}
        for pair in pairs:
            case, baseline = pair['case_id'], pair['clean_case_id']
            assert actual[case]['category']==pair['category'] and actual[case]['task_index']==pair['task_index']
            assert actual[case]['init_state_id']==actual[baseline]['init_state_id']
            ood, clean = records[case], records[baseline]
            assert ood['start']==clean['start'] and clean['success']
            no_early_close = clean['first_closed'] is not None and (ood['first_closed'] is None or
                                                            ood['first_closed'] > clean['first_closed']+EARLY_MARGIN)
            output.append(dict(arm=arm, case=case, clean_case=baseline, category=pair['category'], task=int(pair['task_index']),
                               failed_all_eight=case in overlap, clean_first_closed=clean['first_closed'],
                               ood_first_closed=ood['first_closed'], ood_closed_runs=ood['closed_runs'],
                               ood_delayed_or_absent_closed_command=no_early_close, ood_steps=ood['steps'],
                               ood_success=ood['success'], ood_tail_translation_RMS=ood['tail_120_translation_RMS'],
                               clean_video=actual[baseline]['video'], plus_video=actual[case]['video'],
                               clean_command_hash=clean['action_sha256'], plus_command_hash=ood['action_sha256']))
    data = {}
    for arm in SOURCES:
        data[arm] = {}
        for category in ('Light Conditions','Background Textures','Sensor Noise'):
            for group in ('solved', 'failed', 'failed_all_eight'):
                subset = [r for r in output if r['arm']==arm and r['category']==category and
                          ((r['ood_success'] == (group=='solved')) if group!='failed_all_eight' else r['failed_all_eight'])]
                first = [r['ood_first_closed'] for r in subset if r['ood_first_closed'] is not None]
                cls = {'cases':len(subset), 'never_commanded_sustained_close':len(subset)-len(first),
                       'delayed_or_absent_close_vs_clean':sum(r['ood_delayed_or_absent_closed_command'] for r in subset),
                       'median_first_close_step_when_present':median(first) if first else None,
                       'median_closed_runs':median(r['ood_closed_runs'] for r in subset),
                       'median_tail_translation_RMS':median(r['ood_tail_translation_RMS'] for r in subset)}
                data[arm].setdefault(category,{})[group] = cls
    result = dict(utc=now(), scope='readonly descriptive analysis of previously exposed 120 Plus paired with 20 clean starts',
                  commands_are_not_contacts_or_physical_solutions=True, only_initial_states_paired=True,
                  sustained_command_steps=MIN_CLOSED, delay_margin_steps=EARLY_MARGIN, metrics=data, rows=output,
                  source_hashes={str(p.relative_to(ROOT)):sha(p) for p in (*SOURCES.values(), PAIRING, OVERLAP)},
                  script_sha256=sha(__file__), new_rollouts=0, new_model_updates=0)
    assert not (BASE/'command_timing.json').exists()
    write(BASE/'command_timing.json',result)
    print(data,flush=True)


if __name__=='__main__':
    assert command_segments(np.array([False, True, True, True, True, False, True]))==[(1,5)]
    run()
