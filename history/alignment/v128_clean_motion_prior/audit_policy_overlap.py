"""Measure complementary successes and persistent failures on common development cases."""

from collections import Counter
import csv
import json
from pathlib import Path

from v33.common import ROOT, now, sha, write

from .audit_cpu import BASE


SOURCES = {
    'weight_interpolation': ('v121_adapter_interpolation/evaluation', 'interpolated'),
    'video_weight_merge': ('v122_effective_video_merge/evaluation', 'effective_video_rank8'),
    'noise_consensus': ('v124_future_noise_medoid/development', 'future_noise_medoid'),
}


def analyze(support, original, policies):
    fields = ('Light Conditions', 'Background Textures', 'Sensor Noise')
    sets = {}
    for group in ('all', *fields):
        ids = sorted(cid for cid in support if group == 'all' or original[cid]['category'] == group)
        succeeded = {name: sum(rows[cid] for cid in ids) for name, rows in policies.items()}
        union = [cid for cid in ids if any(rows[cid] for rows in policies.values())]
        failure = sorted(set(ids) - set(union))
        sets[group] = dict(cases=len(ids), successes=succeeded, oracle_successes=len(union),
                           failed_by_all=len(failure), failures_by_task=dict(Counter(original[cid]['task_index'] for cid in failure)),
                           failed_by_all_ids=failure)
    return sets


def run():
    source = ROOT / 'alignment/v100_native_relation_evaluation/full_results/rollouts.csv'
    hashes = {str(source): sha(source)}
    arms = ('none', 'current', 'future')
    with source.open(newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['suite'] == 'plus']
    policies = {arm: {r['case_id']: int(r['success']) for r in rows if r['arm'] == arm} for arm in arms}
    original = {r['case_id']: r for r in rows if r['arm'] == 'none'}
    assert {len(z) for z in policies.values()} == {120}
    for name, (folder, arm) in SOURCES.items():
        subset = {}
        for f in sorted((ROOT / 'alignment' / folder).glob('verified_shard*.json')):
            shard = json.loads(f.read_text())['rows']
            assert len(shard) == 40
            for r in shard:
                if r['suite'] != 'plus':
                    continue
                cid = r['case_id']
                assert original[cid]['category'] == r['category'] and original[cid]['task_index'] == str(r['task_index'])
                if r['arm'] == arm:
                    assert cid not in subset
                    subset[cid] = r['success']
                else:
                    assert policies['none'][cid] == r['success']
            hashes[str(f)] = sha(f)
        policies[name] = subset
    without_medoid = {k: v for k, v in policies.items() if k != 'noise_consensus'}
    choices = {'original_full_120': {k: policies[k] for k in arms},
               'original_and_merges': without_medoid, 'all_six': policies}
    results = {name: analyze(set.intersection(*(set(x) for x in group.values())), original, group)
               for name, group in choices.items()}
    write(BASE / 'development_policy_overlap.json', dict(utc=now(), scope='matched already exposed development cases only',
          results=results, record_sha256=hashes, oracle_interpretation='per-case best existing whole trajectory with perfect selection; not a deployable controller'))
    print({name: {group: {k: v[k] for k in ('cases', 'oracle_successes', 'failed_by_all')} for group, v in r.items()}
           for name, r in results.items()}, flush=True)


if __name__ == '__main__':
    run()
