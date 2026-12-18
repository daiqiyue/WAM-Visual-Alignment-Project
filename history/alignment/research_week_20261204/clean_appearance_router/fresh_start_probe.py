"""Read reset fingerprints on specified incomplete pairs before sending any action."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from research_week_20261204.scene_retrieval_alignment import direct as old
from research_week_20261204.scene_retrieval_alignment import full_panel as panel
from .fresh_panel_plan import HERE, LOCK, checked_lock, verified_arms
from .fresh_panel_run import renderer
from .fresh_runtime_amendment import check_amendment


ANCHORS = {'confirm_clean_t02_i40': '7582661', 'confirm_clean_t02_i41': '7582661',
           'confirm_clean_t07_i40': '7583063'}
REPEATS = 3


def read_first_input(case, root):
    dest = root / 'reset'
    with renderer(root, 'clean', 'warm_baseline') as (pipe, worker):
        pipe.send(('trial', case['spec'], str(dest)))
        if not pipe.poll(180):
            return dict(status='initial_observation_timeout', worker_alive=worker.is_alive())
        kind, *payload = pipe.recv()
        if kind != 'action':
            assert kind == 'error', (kind, payload)
            return dict(status='renderer_error_before_action', error=payload[0])
        observation, seed = payload
        assert seed == case['spec']['policy_seed'] == 7
        # Closing the connection stops the renderer while it is waiting for the first policy action.
        pipe.close()
        guard = panel.read(dest / 'raw_initial_state_guard.json')
        assert guard['passed'] and guard['source'] == case['raw_initial_state_file']
        assert guard['requested_init_state_id'] == case['spec']['init_state_id']
        assert guard['canonical_float64_sha256'] == case['raw_float64_sha256']
        fields = dict(image_sha256=old.array_hash(observation.image),
                      wrist_sha256=old.array_hash(observation.wrist_image),
                      proprio_sha256=old.array_hash(observation.proprio),
                      instruction=observation.instruction)
        state = np.load(dest / 'initial_sim_state.npy', allow_pickle=False)
        return dict(status='captured_before_action', observation=fields,
                    physics=old.array_hash(state), raw=guard['canonical_float64_sha256'])


def main(case_ids):
    allocation = old.live_allocation()
    plan = checked_lock()
    check_amendment()
    assert old.checked_renderer(old.CONTRACT)['identity_sha256'] == plan['renderer']
    selected = {case['case_id']: case for case in plan['cases'] if case['case_id'] in case_ids}
    assert set(selected) == set(case_ids) and all(case['suite'] == 'clean' for case in selected.values())
    folder = HERE / f"fresh_start_probe_{allocation['JobId']}"
    folder.mkdir()
    rows = []
    for cid in case_ids:
        case = selected[cid]
        assert panel.sha(Path(case['raw_initial_state_file'])) == case['raw_initial_state_file_sha256']
        anchor_job = ANCHORS[cid]
        anchor_path = HERE / f'fresh_panel_run_{anchor_job}' / cid / 'native' / 'verified.json'
        anchor = verified_arms(case)['native']
        assert anchor['job'] == anchor_job and anchor == panel.read(anchor_path)
        expected = anchor['first']
        attempts = []
        for repeat in range(REPEATS):
            actual = read_first_input(case, folder / f'{cid}_{repeat}')
            if actual['status'] == 'captured_before_action':
                actual['field_matches'] = {
                    key: actual['observation'][key] == value for key, value in expected['observation'].items()
                }
                actual['field_matches'].update(physics=actual['physics'] == expected['physics'],
                                               raw=actual['raw'] == expected['raw'])
                actual['exact_match'] = all(actual['field_matches'].values())
            panel.write(folder / f'{cid}_{repeat}.json', actual)
            print(cid, repeat, actual.get('field_matches', actual['status']), flush=True)
            attempts.append(actual)
        rows.append(dict(case=cid, anchor_receipt=panel.sha(anchor_path), expected=expected, attempts=attempts))
    panel.write(folder / 'verified.json', dict(job=allocation, plan=panel.sha(LOCK), renderer=plan['renderer'],
                source=panel.sha(Path(__file__)), attempts=rows, policy_actions_sent=0, scored_rollouts=0))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('case', nargs='+', choices=sorted(ANCHORS))
    args = parser.parse_args()
    assert len(set(args.case)) == len(args.case)
    main(args.case)
