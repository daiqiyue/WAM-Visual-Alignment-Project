"""Reserve and qualify an unscored physical-start panel for the frozen gate."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from pathlib import Path
from unittest.mock import patch

from evaluation_exposure.heldout_candidates import case_record
from v33.common import digest

from ..camera_geometry_gate import landmark_camera_reservation as camera
from ..first_grasp_gate import shadow as candidate
from ..grasp_frame import fresh_headless, fresh_reservation
from ..heldout_reporting import reserve_broad_confirmation as broad


HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
OUTPUT = HERE / "reservation.json"
CAPACITY = HERE / "capacity.json"
DIFFICULTIES = (2, 4)
TAG = "long-first-grasp-heldout-dec07-v1"


def prior_panels():
    registration = WEEK / "independent_registration/execution.json"
    first_confirmation = WEEK / "heldout_reporting/confirmation_policy_lock.json"
    larger_confirmation = broad.LOCK
    grasp_confirmation = fresh_reservation.OUTPUT
    previous = [r["case"] for r in broad.read(registration)["records"].values()]
    previous.extend(r["case"] for r in broad.read(first_confirmation)["records"].values())
    previous.extend(broad.read(larger_confirmation)["cases"])
    previous.extend(broad.read(grasp_confirmation)["records"])
    assert len(previous) == len({r["case_id"] for r in previous}) == 780
    return previous, [registration, first_confirmation, larger_confirmation, grasp_confirmation]


def reserve():
    import torch

    assert not OUTPUT.exists()
    torch.set_num_threads(1)
    gate = candidate.checked()
    execution = candidate.HERE/"direct_lock.json"
    assert broad.read(execution)["checkpoint"] == gate["checkpoint"]
    catalog = camera.read_catalog()
    names, indices, hashes, evidence, planned, _ = broad.audited_exposure(catalog)
    previous, sources = prior_panels()
    formal = broad.read(camera.FORMAL)
    camera_panel = broad.read(camera.LOCK)
    protected = [*previous, *[r['case'] for r in formal['records'].values()],
                 *camera_panel['clean'], *camera_panel['camera']]
    fresh_reservation.protect(protected, names, indices, hashes)
    former_ids = {r["case_id"] for r in protected}
    coverage_path = broad.capacity.earlier.ASSET_COVERAGE
    with coverage_path.open(newline="") as stream:
        coverage = {r["name"]: r for r in csv.DictReader(stream)}
    layouts = broad.available_layouts(catalog, names, names | planned, hashes, coverage)
    regular = defaultdict(list)
    category_layout = broad.capacity.LAYOUT
    groups = broad.capacity.GROUPS
    for row in catalog:
        category = row['category']
        if (category in groups and category != category_layout
                and row['base_state_shortcut_matches_official'] == 'True'
                and Path(row['bddl']).is_file() and Path(row['official_initial_states']).is_file()):
            regular[int(row['base_task_index']), category].append(row)

    usable = {t: [case for case, roots in layouts[t] if not broad.missing_for(roots)] for t in range(10)}
    counts = {t: dict(official_new=len(layouts[t]), local_new=len(usable[t])) for t in range(10)}
    broad.write(CAPACITY, dict(layout=counts, excluded_known_ids=len(former_ids), exposure=evidence,
                              scoring_outcomes_used=0, plus_training_inputs=0))
    insufficient = [t for t in range(10) if len(usable[t]) < 2]
    assert not insufficient, ("Two unseen local layouts required per task", insufficient, counts)

    records, taken = [], set()
    for task in range(10):
        template = next(c for c in previous if c['task_index'] == task and c['category'] == 'Clean')
        with patch.multiple(broad, DIFFICULTIES=DIFFICULTIES, TAG=TAG):
            anchors, states, _ = broad.reserve_anchors(task, template, indices[task], hashes, taken)
        records.extend(anchors)
        for category in groups:
            if category == category_layout:
                for difficulty in DIFFICULTIES:
                    options = [c for c in usable[task] if c['raw_float64_sha256'] not in taken]
                    case = min(options, key=lambda c: (abs(c['difficulty']-difficulty), digest([TAG, task,c['name']])))
                    taken.add(case['raw_float64_sha256'])
                    records.append(case)
                continue
            options = [c for c in regular[task, category] if c['official_initial_states'] == template['state_path']]
            for anchor, difficulty in zip(anchors, DIFFICULTIES, strict=True):
                case = min(options, key=lambda c: (c['name'] in names, abs(int(c['difficulty_level'])-difficulty),
                                                  digest([TAG, task,c['name']])))
                options.remove(case)
                raw = case_record(case, anchor['init_state_id'], states, names)
                item = broad.capacity.earlier.specification(raw, states)
                assert item['raw_float64_sha256'] == anchor['raw_float64_sha256']
                records.append(dict(item, clean_pair=anchor['case_id']))
    assert len(taken) == 40 and not taken & hashes
    case_ids = {r['case_id'] for r in records}
    assert len(case_ids) == len(records) == 160 and not case_ids & former_ids
    assert Counter((r['task_index'], r['category']) for r in records) == {
        (t, g): 2 for t in range(10) for g in ('Clean', *groups)}
    sources.extend((Path(__file__), HERE/"protocol.md", CAPACITY, execution, candidate.PLAN, coverage_path,
                    camera.FORMAL, camera.LOCK, broad.capacity.earlier.INVENTORY))
    repeat = Counter(r['category'] for r in records if r.get('official_name_in_recorded_sources'))
    broad.write(OUTPUT, dict(sources={str(p): broad.sha(p) for p in sources}, records=records,
                              independent_raw_states=len(taken), reused_variant_names=dict(repeat),
                              policy_rollouts=0, plus_training_inputs=0, scoring_outcomes_used=0,
                              checkpoint=gate['checkpoint'], reset_verified=False))
    print('Reserved 160 new cases with 40 distinct raw states', dict(repeat), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('reserve', 'qualify', 'verify'))
    parser.add_argument('root', type=Path, nargs='?')
    parser.add_argument('shard', type=int, nargs='?')
    args = parser.parse_args()
    if args.mode == 'reserve':
        reserve()
    else:
        with patch.object(fresh_headless, 'OUTPUT', OUTPUT):
            if args.mode == 'qualify':
                fresh_headless.qualify(args.root, args.shard)
            else:
                fresh_headless.verify(args.root)
