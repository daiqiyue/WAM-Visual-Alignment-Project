"""Reserve and qualify an unscored physical-start panel for the frozen gate."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import os
from pathlib import Path
import sys
from unittest.mock import patch

from evaluation_exposure.heldout_candidates import case_record
from v33.common import digest

from ..camera_geometry_gate import landmark_camera_reservation as camera
from ..first_grasp_gate import shadow as candidate
from ..grasp_frame import fresh_reservation
from ..heldout_reporting import qualify_headless as reset
from ..heldout_reporting import reserve_broad_confirmation as broad


HERE = Path(__file__).resolve().parent
WEEK = HERE.parent
OUTPUT = HERE / "reservation.json"
CAPACITY = HERE / "capacity.json"
HEADLESS_ONLY = WEEK.parent / "evaluation_exposure/layout_reset_CPU_7184721.json"
PRIOR_RESERVATION = WEEK.parent / "evaluation_reservation_20261115/reservation_manifest.json"
RECOVERED_CAPACITY = HERE / "capacity_reconciliation.json"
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


def headless_only(catalog, seen, previous, evidence):
    row, = [r for r in catalog if r['official_id'] == '2051']
    assert row['category'] == broad.capacity.LAYOUT and int(row['base_task_index']) == 7
    assert not any(c.get('name') == row['name'] for c in previous)
    proof = broad.read(HEADLESS_ONLY)
    assert proof['policy_actions'] == proof['rendered_images'] == proof['new_rollouts'] == 0
    test, = [p for p in proof['cases'] if p['official_registry_id'] == 2051]
    assert test['two_independent_resets_exact'] and test['raw_equals_restored']
    raw = broad.read(PRIOR_RESERVATION)
    prior, = [p for p in raw['plus_cases'] if p['official_id'] == 2051]
    assert not prior['known_protocol_exposure'] and prior['policy_execution'] == 'notrun_by_this_reservation'
    token = row['name'].encode()
    case_id = b'plus_long_2051_i00'
    mentions = []
    for filename, provenance in evidence.items():
        if provenance.get('matched_names',1) == 0:
            continue
        path = Path(filename)
        payload = path.read_bytes()
        if token in payload or case_id in payload:
            mentions.append(path)
    assert set(mentions) == {HEADLESS_ONLY, PRIOR_RESERVATION}, mentions
    states = broad.capacity.states(row['official_initial_states'],True)
    case = broad.capacity.earlier.specification(case_record(row,0,states,seen),states)
    assert case['raw_float64_sha256'] == test['raw_sha256']
    assert broad.sha(Path(case['state_path'])) == test['state_asset_sha256']
    assert not reset.missing_local(reset.model_roots([case]))
    return dict(case, prior_headless_reset_only=True)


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
    assert broad.read(CAPACITY)['layout']['7']['official_new'] == 0
    assert [t for t in range(10) if len(usable[t]) < 2] == [7] and not usable[7]
    recovered = headless_only(catalog,names,protected,evidence)
    usable[7].append(recovered)
    hashes.discard(recovered['raw_float64_sha256'])
    hashes.discard(recovered['state_row_sha256'])
    broad.write(RECOVERED_CAPACITY, dict(layout=counts, recovered_unscored_case=recovered['case_id'],
                headless_receipt=broad.sha(HEADLESS_ONLY), prior_reservation=broad.sha(PRIOR_RESERVATION),
                original_capacity=broad.sha(CAPACITY), excluded_known_ids=len(former_ids),
                scoring_outcomes_used=0, plus_training_inputs=0))

    records, taken = [], set()
    for task in range(10):
        template = next(c for c in previous if c['task_index'] == task and c['category'] == 'Clean')
        with patch.multiple(broad, DIFFICULTIES=DIFFICULTIES, TAG=TAG):
            anchors, states, _ = broad.reserve_anchors(task, template, indices[task], hashes, taken)
        records.extend(anchors)
        for category in groups:
            if category == category_layout:
                for difficulty in DIFFICULTIES[:1 if task == 7 else 2]:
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
    assert len(taken) == 39 and not taken & hashes
    case_ids = {r['case_id'] for r in records}
    assert len(case_ids) == len(records) == 159 and not case_ids & former_ids
    assert Counter((r['task_index'], r['category']) for r in records) == {
        (t, g): 1 if (t,g) == (7,category_layout) else 2 for t in range(10) for g in ('Clean', *groups)}
    sources.extend((Path(__file__), HERE/"protocol.md", CAPACITY, RECOVERED_CAPACITY, execution, candidate.PLAN,
                    coverage_path, camera.FORMAL, camera.LOCK, broad.capacity.earlier.INVENTORY,
                    HEADLESS_ONLY, PRIOR_RESERVATION))
    repeat = Counter(r['category'] for r in records if r.get('official_name_in_recorded_sources'))
    broad.write(OUTPUT, dict(sources={str(p): broad.sha(p) for p in sources}, records=records,
                              independent_raw_states=len(taken), reused_variant_names=dict(repeat),
                              policy_rollouts=0, plus_training_inputs=0, scoring_outcomes_used=0,
                              checkpoint=gate['checkpoint'], reset_verified=False))
    print('Reserved 159 policy-unscored cases with 39 distinct raw states', dict(repeat), flush=True)


def design():
    locked = broad.read(OUTPUT)
    assert all(broad.sha(Path(p)) == h for p,h in locked['sources'].items())
    assert locked['policy_rollouts'] == locked['plus_training_inputs'] == locked['scoring_outcomes_used'] == 0
    return locked


def qualify(root, shard):
    import torch
    from expanded_plus.environment import official_state
    from expanded_plus.protocol import CONFIG
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    dest = root/f'shard_{shard}'
    dest.mkdir()
    prepare_simulator_logging(dest)
    sys.path.insert(0,str(reset.VENDOR.parents[1]))
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    from libero.libero.envs.env_wrapper import ControlEnv

    torch.set_num_threads(1)
    assert Path(sys.modules[ControlEnv.__module__].__file__).resolve().is_relative_to(reset.VENDOR)
    records = sorted([c for c in design()['records'] if c['task_index']%5 == shard],
                     key=lambda c: (c['category'] != 'Clean',c['case_id']))
    assert not reset.missing_local(reset.model_roots(records))
    checks, anchors = {}, {}
    for case in records:
        cid = case['case_id']
        raw = official_state(case)
        first, second = [reset.observe(ControlEnv,case,raw,10) for _ in range(2)]
        assert first == second, cid
        if case['category'] == 'Clean':
            anchors[cid] = first['physics']
        elif case['category'] in reset.VISUAL_AND_LANGUAGE:
            assert first['physics'] == anchors[case['clean_pair']], cid
        checks[cid] = dict(first,case=cid,category=case['category'],exact_repetitions=2)
        broad.write(dest/f'{cid}.json',checks[cid])
    broad.write(dest/'verified.json',dict(manifest=broad.sha(OUTPUT),checks=checks))


def verify(root):
    records = design()['records']
    checks = {}
    for i in range(5):
        result = broad.read(root/f'shard_{i}/verified.json')
        assert result['manifest'] == broad.sha(OUTPUT) and not checks.keys() & result['checks'].keys()
        checks.update(result['checks'])
    assert checks.keys() == {r['case_id'] for r in records}
    by_category = Counter(r['category'] for r in checks.values())
    assert len(checks) == 159 and by_category[broad.capacity.LAYOUT] == 19
    broad.write(root/'verified.json',dict(manifest=broad.sha(OUTPUT),by_category=dict(by_category),checks=checks,
        passed=len(checks),policy_actions=0,rendered_observations=0,scored_rollouts=0,plus_training_inputs=0))
    print('Official physics qualification', len(checks), dict(by_category), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('reserve', 'qualify', 'verify'))
    parser.add_argument('root', type=Path, nargs='?')
    parser.add_argument('shard', type=int, nargs='?')
    args = parser.parse_args()
    if args.mode == 'reserve':
        reserve()
    elif args.mode == 'qualify':
        qualify(args.root, args.shard)
    else:
        verify(args.root)
