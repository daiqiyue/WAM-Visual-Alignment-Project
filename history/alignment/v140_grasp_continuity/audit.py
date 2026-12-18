"""Measure reachable cases for a fixed gripper continuity rule without new rollouts."""

from collections import Counter
import csv
import os
from pathlib import Path

import numpy as np

from v6.data import Windows
from v33.common import ROOT, now, sha, write
from v128_clean_motion_prior.retrieval import read_episode
from v131_failure_mechanics.audit_commands import SOURCES, read, trial


BASE = Path(__file__).resolve().parent
CHUNK = 8
FLANK = 2
MAX_OPEN = 2


def suppress_open_gaps(block, previous):
    """Only use commands before the block and predicted commands within it."""
    block, previous = np.asarray(block, dtype=bool), np.asarray(previous, dtype=bool)
    assert block.ndim == previous.ndim == 1 and len(block) <= CHUNK and len(previous) <= FLANK
    buffered = np.r_[previous, block]
    proposed = block.copy()
    for index in range(len(previous), len(buffered)):
        if buffered[index] or index < FLANK or not buffered[index-FLANK:index].all():
            continue
        for length in range(1, MAX_OPEN+1):
            stop = index+length
            if stop+FLANK <= len(buffered) and not buffered[index:stop].any() and buffered[stop:stop+FLANK].all():
                proposed[index-len(previous):stop-len(previous)] = True
                break
    return proposed


def audit_commands(commands, logged_prefix=False):
    result = []
    upper = len(commands)-(len(commands)%CHUNK if logged_prefix else 0)
    for start in range(0, upper, CHUNK):
        block = commands[start:min(start+CHUNK,upper)]
        prior = commands[max(0,start-FLANK):start]
        chosen = suppress_open_gaps(block, prior)
        result.extend((start+np.flatnonzero(chosen != block)).tolist())
    return result


def tests():
    def bits(text):
        return np.array([x=='1' for x in text])
    assert suppress_open_gaps(bits('11001100'),bits('')).tolist() == bits('11111100').tolist()
    assert suppress_open_gaps(bits('00110000'),bits('11')).tolist() == bits('11110000').tolist()
    assert suppress_open_gaps(bits('11000111'),bits('')).tolist() == bits('11000111').tolist()
    assert suppress_open_gaps(bits('11111110'),bits('')).tolist() == bits('11111110').tolist()
    assert audit_commands(bits('11111111' + '0111'),logged_prefix=True) == []
    return dict(short_enclosed_gap=True, cross_boundary_history=True, no_shortened_sustained_release=True,
                no_peek_past_prediction_end=True, incomplete_saved_final_blocks_excluded=True)


def clean_demos(split):
    dataset = Windows(split)
    reports = []
    for item in dataset.episodes:
        _, action = read_episode(dataset,item)
        assert np.isin(action[:,6],[0.,1.]).all()
        timestamps = audit_commands(action[:,6]<.5)
        reports.append(dict(episode=item['episode_index'],task=item['task_index'],frames=len(action),
                            changed_steps=timestamps))
    return reports


def archived(source):
    with source.open(newline='') as stream:
        originals = [r for r in csv.DictReader(stream) if r['arm']=='none']
    assert len(originals)==len({r['case_id'] for r in originals})==140
    paired_starts = {}
    out = []
    for row in originals:
        data = trial(row)
        raw = np.load(Path(row['metadata']).with_name('actions.npy'),allow_pickle=False)
        assert sha(Path(row['metadata']).with_name('actions.npy'))==row['executed_action_array_sha256']
        changed = audit_commands(raw[:,6]>0,logged_prefix=True)
        cid = row['case_id']
        init = f"clean_t{int(row['task_index']):02d}_i{int(row['init_state_id']):02d}"
        assert paired_starts.setdefault(init,data['start'])==data['start']
        assert bool(int(row['success']))==data['success']
        incomplete = len(raw)%CHUNK
        assert data['success'] or incomplete==0, 'Upper bound requires every failed trace to include complete chunks'
        out.append(dict(case_id=cid,physical_start_sha256=data['start'][0],category=row['category'],suite=row['suite'],
                        success=data['success'],task=int(row['task_index']),total_steps=len(raw),
                        modified_original_commands=changed,saved_partial_end_steps=incomplete))
    assert Counter(x['category'] for x in out)=={'Clean':20,'Light Conditions':40,'Background Textures':40,'Sensor Noise':40}
    return out


def summarize(rows):
    metrics = {}
    for cat in ('Clean','Plus','Light Conditions','Background Textures','Sensor Noise'):
        group = [r for r in rows if r['category']==cat or (cat=='Plus' and r['suite']=='plus')]
        changed = [r for r in group if r['modified_original_commands']]
        possible = [r['case_id'] for r in changed if not r['success']]
        successes = sum(r['success'] for r in group)
        metrics[cat] = dict(cases=len(group),known_successes=successes,changed_observed_trials=len(changed),
                            reachable_failed_trials=possible,optimistic_successes_at_most=successes+len(possible))
    return metrics


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    results = {split:clean_demos(split) for split in ('train','validation')}
    assert len(results['train'])==308 and len(results['validation'])==71
    assert not {r['episode'] for r in results['train']}&{r['episode'] for r in results['validation']}
    aggregates={k:dict(episodes=len(v),frames=sum(x['frames'] for x in v),demos_changed=sum(bool(x['changed_steps']) for x in v),
                       command_steps_changed=sum(len(x['changed_steps']) for x in v)) for k,v in results.items()}
    all_rows = {name:archived(path) for name,path in SOURCES.items()}
    first,second = [{r['case_id']:r for r in rows} for rows in all_rows.values()]
    assert set(first)==set(second)
    for cid in first:
        assert first[cid]['physical_start_sha256'] == second[cid]['physical_start_sha256']
    metrics = {name:summarize(rows) for name,rows in all_rows.items()}
    out = BASE/'completed.json'
    assert not out.exists()
    files = [Path(__file__), BASE/'AUDIT_CPU.sbatch',ROOT/'dataset_split_v3.json',ROOT/'alignment/v131_failure_mechanics/audit_commands.py',*SOURCES.values()]
    write(out,dict(utc=now(), status='complete_shadow_reachability_audit',job=os.environ['SLURM_JOB_ID'],
                   source_sha256={str(f):sha(f) for f in files},tests=tests(),controls=dict(chunk=CHUNK,flank=FLANK,max_open_gap=MAX_OPEN),
                   clean_only_demo_source=True,no_policy_or_rule_fit=True,previously_exposed_results_used_for_diagnostic_only=True,
                   final_test_access=False,clean_expert=aggregates,clean_expert_rows=results,archived_metrics=metrics,archived_rows=all_rows,
                   interpretation='A failed rollout with no affected command would have followed the same actions until its recorded terminal state; the optimistic bound assumes all affected failures become successes and preserves all prior successes. No new execution was simulated.',new_training_steps=0,new_rollouts=0))
    print(aggregates,metrics,flush=True)


if __name__ == '__main__':
    tests()
    main()
