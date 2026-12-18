"""Measure the coverage that a later clean readout could add to the locked pilot."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from research_week_20261204.grasp_handoff.model import opening
from .early_feedback import FIT, HERE, LOCK, TRAIN, confirmation, load_policy, placement, read, sha, write


def audit():
    coverage_path = HERE/'early_feedback_archived_coverage.json'
    coverage = read(coverage_path)
    lock = read(LOCK)
    assert coverage['fit_lock']==sha(LOCK) and not coverage['new_rollouts']
    heads = read(FIT/'heads.json')['heads']
    assert sha(FIT/'heads.json')==read(FIT/'verified.json')['heads']
    roles = {lead:{tuple(row) for row in heads[str(lead)]['roles']} for lead in (48,32)}
    source = read(TRAIN)
    labels = defaultdict(list)
    for path,digest in source['files'].items():
        path = Path(path)
        assert sha(path)==digest
        for r in read(path)['rows']:
            if r['lead'] in (48,32) and (str(r['task']),*r['goal']) in roles[r['lead']]:
                labels[r['task'],r['episode'],r['lead']].append(r)
    names = read(Path(confirmation.renderer.checked_lock()['instruction_map']))['instruction_map']
    base = read(confirmation.original.HERE/'results_0/verified.json')
    assert base['lock']==lock['parent']
    archived = {r['case']:r for r in base['rows']}
    floor = load_policy()['floor']
    rows = []
    for r in coverage['rows']:
        if r['actor']!='retrieval':
            continue
        cid = r['case']
        original = read(Path(archived[cid]['receipts']['router']))
        assert original['choice']=='retrieval'
        task = names[original['first']['instruction']]
        candidate = {}
        with np.load(placement.original.LIBRARY/f'task_{task}'/'library.npz',allow_pickle=False) as bank:
            for episode in r['matched_donors']:
                actions,poses = bank[f'e{episode}_cmd'],bank[f'e{episode}_pose']
                leads = {}
                for lead in (48,32):
                    leads[str(lead)] = []
                    for target in labels[task,episode,lead]:
                        release = target['opening']
                        k = ((release-lead+7)//8)*8
                        if (4<=k<min(release,original['steps']) and opening(poses[k])>=floor+.006
                            and np.all(actions[k-4:k,6]>0) and np.all(actions[k:min(k+8,release),6]>0)):
                            leads[str(lead)].append(dict(activate_at=k,release=release,goal=target['goal']))
                candidate[episode] = leads
        primary = any(b['48'] for b in candidate.values())
        fallback = any(b['32'] or b['48'] for b in candidate.values())
        assert primary==r['fits_at_least_one']
        rows.append(dict(case=cid,category=r['category'],archived_success=r['archived_success'],
                         primary=primary,primary_or_later=fallback,candidates=candidate))
    counts = {}
    for category in ('Clean','Background Textures'):
        group = [r for r in rows if r['category']==category]
        counts[category] = dict(retrieval=len(group),primary=sum(r['primary'] for r in group),
            primary_or_later=sum(r['primary_or_later'] for r in group),
            extra_archived_failures=sum(r['primary_or_later'] and not r['primary'] and not r['archived_success'] for r in group))
    write(HERE/'early_timing_support.json',dict(archive=sha(coverage_path),clean_fit=sha(FIT/'heads.json'),
          logged_policy_uses_only_48=True, prospect_not_rollouts=True, counts=counts, rows=rows))
    print(counts,flush=True)


if __name__=='__main__':
    audit()
