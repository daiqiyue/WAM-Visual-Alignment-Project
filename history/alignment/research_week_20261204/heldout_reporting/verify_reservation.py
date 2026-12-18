"""Validate the frozen official Long case structure without resetting a simulator."""

from collections import Counter
from functools import lru_cache
from pathlib import Path

from research_week_20261204.camera_geometry_gate.qualify import read, sha, write
from .confirmatory_capacity import GROUPS, HERE, LAYOUT


SOURCE = HERE/'post_route_reservation_after_assets.json'
CAPACITY = HERE/'post_route_capacity_after_assets.json'
DOWNLOAD = HERE/'post_route_layout_assets_verified.json'
RECEIPT = HERE/'post_route_reservation_verified.json'


@lru_cache(maxsize=None)
def file_hash(path):
    return sha(Path(path))


def verify():
    reservation = read(SOURCE)
    capacity = read(CAPACITY)
    assert capacity['sealed'] and not capacity['asset_or_case_capacity_shortfalls']
    assert capacity['scores_used_for_selection']==reservation['scores_used_for_selection']==0
    assert reservation['scored_rollouts']==reservation['plus_training_inputs']==0
    cases = reservation['cases']
    assert len(cases)==len({c['case_id'] for c in cases})==160
    balance = Counter((c['task_index'],c['category']) for c in cases)
    assert balance == {(t,g):2 for t in range(10) for g in ('Clean',*GROUPS)}
    clean = {(c['task_index'],c['init_state_id']):c for c in cases if c['category']=='Clean'}
    clean_hashes = {c['raw_float64_sha256'] for c in clean.values()}
    assert len(clean_hashes)==len(clean)==20
    reused = Counter()
    layout_hashes = set()
    for c in cases:
        assert c['seed']==7
        assert file_hash(c['state_path'])==c['state_file_sha256'] and file_hash(c['bddl'])==c['bddl_sha256']
        if c['category']==LAYOUT:
            assert c['init_state_id']==0 and c['state_resolution']=='variant_layout'
            assert not c['official_name_in_recorded_sources']
            assert c['raw_float64_sha256'] not in layout_hashes and c['raw_float64_sha256'] not in clean_hashes
            layout_hashes.add(c['raw_float64_sha256'])
        elif c['category']!='Clean':
            anchor = clean[c['task_index'],c['init_state_id']]
            assert (c['raw_float64_sha256'],c['state_path'])==(anchor['raw_float64_sha256'],anchor['state_path'])
            reused[c['category']] += int(c['official_name_in_recorded_sources'])
    assert len(layout_hashes)==20
    verification = dict(reservation=sha(SOURCE),capacity=sha(CAPACITY),layout_assets=sha(DOWNLOAD),
                        cases=len(cases),tasks=10,per_category=dict(Counter(c['category'] for c in cases)),
                        previously_recorded_variant_names=dict(reused),distinct_layout_states=len(layout_hashes),
                        clean_anchors=len(clean),unique_input_files=file_hash.cache_info().currsize,
                        scored_rollouts=0,rendered_observations=0)
    write(RECEIPT,verification)
    print(verification,flush=True)


if __name__=='__main__':
    verify()
