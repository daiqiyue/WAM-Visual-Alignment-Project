"""Check whether a separate Long variant panel is available in the local assets."""

from collections import Counter
import csv
from pathlib import Path

from evaluation_exposure.inventory import matching_names, sources
from .qualify import ALIGN, HERE, WEEK, read, sha, write


def main():
    inventory = ALIGN / 'evaluation_scope_20261115/long_variants_inventory.csv'
    layouts = ALIGN / 'evaluation_exposure/layout_custom_asset_coverage.csv'
    with inventory.open(newline='') as handle:
        variants = list(csv.DictReader(handle))
    assert len(variants) == len({row['name'] for row in variants}) == 2519
    names = {row['name'] for row in variants}
    prior = set(sources())
    prior_reservation = ALIGN / 'evaluation_reservation_20261115/reservation_manifest_reconciled.json'
    prior.update((ALIGN / 'evaluation_exposure/heldout_environment_candidates.json',
                  WEEK / 'clean_appearance_router/fresh_panel_lock.json',
                  WEEK / 'clean_appearance_router/expanded_comparison_lock.json'))
    reservation = read(prior_reservation)
    exposed = {row['name'] for row in reservation['plus_cases'] if row['known_protocol_exposure']}
    assert len(exposed) == reservation['known_local_protocol_variants'] and exposed <= names
    scanned = {str(prior_reservation): dict(sha256=sha(prior_reservation), recorded_official_names=len(exposed),
                                          scope='Only rows marked known_protocol_exposure.')}
    for path in sorted(prior):
        found = matching_names(path, names)
        exposed.update(found)
        scanned[str(path)] = dict(sha256=sha(path), recorded_official_names=len(found))
    with layouts.open(newline='') as handle:
        supported_layouts = {row['name'] for row in csv.DictReader(handle) if row['local_custom_object_files_complete'] == 'True'}
    all_cells = {(int(row['base_task_index']), row['category']) for row in variants}
    available = Counter()
    for row in variants:
        category = row['category']
        if row['name'] in exposed or (category == 'Objects Layout' and row['name'] not in supported_layouts):
            continue
        if Path(row['bddl']).is_file() and Path(row['official_initial_states']).is_file():
            available[int(row['base_task_index']), category] += 1
    families = sorted({category for _, category in all_cells})
    counts = {family: dict(available=sum(count for (_, cat), count in available.items() if cat == family),
                           minimum_per_task=min(available[task, cat] for task, cat in all_cells if cat == family))
              for family in families}
    write(HERE / 'holdout_capacity.json', dict(inventory=sha(inventory), layout_coverage=sha(layouts),
          excluded_recorded_names=len(exposed), counts=counts, scanned=scanned, cases_selected=0,
          scoped_limits='Asset filenames and recorded canonical variant names only. Reset validity and prior-trajectory '
                        'exposure are separate checks. Language availability does not test policy compatibility.'))
    print(counts, flush=True)


if __name__ == '__main__':
    main()
