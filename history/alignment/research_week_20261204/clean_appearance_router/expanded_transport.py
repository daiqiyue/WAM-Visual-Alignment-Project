"""Qualify the frozen policies on old fixtures through the official expanded renderer."""

import json
import multiprocessing as mp
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from expanded_plus import rollout_smoke
from expanded_plus.rollout import renderer
from research_week_20261204.scene_retrieval_alignment import direct as old
from research_week_20261204.scene_retrieval_alignment import full_panel as panel
from .appearance import pack
from .fresh_evaluation import PairedPolicy
from .fresh_panel_plan import ARMS, HERE, LOCK, checked_lock


FIXTURES = (683, 1934, 290)


class TransportPolicy(PairedPolicy):
    def reset(self):
        random.seed(7)
        return super().reset()

    def action(self, current, seed):
        if self.calls == 0:
            start = panel.read(self.dest / 'canonical_start_guard.json')
            assert start['passed']
            guard = self.dest / 'raw_initial_state_guard.json'
            raw = panel.read(guard)
            assert raw['passed'] and raw['float64_sha256'] == self.case['raw_float64_sha256']
            # Both renderer schemas hash the same official float64 row.
            panel.write(guard, dict(raw, canonical_float64_sha256=raw['float64_sha256']))
            fields = ('image_sha256', 'wrist_sha256', 'proprio_sha256', 'instruction')
            observation = {key: start['actual'][key] for key in fields}
            if self.expected_start is None:
                assert self.arm_under_test == 'native'
                self.expected_start = dict(observation=observation,
                    physics=start['actual']['post_warmup_simulator_state_sha256'], raw=raw['float64_sha256'])
            panel.write(self.dest / 'first_actor_input.json', observation)
        return super().action(current, seed)


@torch.no_grad()
def main():
    with patch.object(rollout_smoke, 'FIXTURE_IDS', FIXTURES):
        cases = rollout_smoke.exposed_fixtures()
    assert len(cases) == 3
    plan = checked_lock()
    allocation = old.live_allocation()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    weights = panel.read(Path(plan['weights']))
    models = panel.read(Path(plan['ranking_models']))
    cameras = panel.read(Path(plan['camera_calibration']))['camera_calibration']
    names = panel.read(Path(plan['instruction_map']))['instruction_map']
    assert all(case['actual_prior_instruction'] in names for case in cases)
    banks = {}
    for task in range(10):
        split, banks[task] = old.load(task)
        assert split['names'] == [entry['name'] for entry in models[str(task)]]
    out = HERE / f"expanded_transport_{allocation['JobId']}"
    out.mkdir()
    rows = []
    with TemporaryDirectory() as scratch:
        features = old.Extractor(Path(scratch) / 'runtime')
        assert features.point['receipt']['sha256'] == plan['checkpoint']
        policy = TransportPolicy(features, models, cameras, banks, names)
        policy.arm = 'base'
        policy.threshold = weights['threshold']
        policy.params = {key: pack(record) for key, record in weights['models'].items()}
        ctx = mp.get_context('spawn')
        parent, child = ctx.Pipe()
        process = ctx.Process(target=renderer, args=(child, str(out / 'renderer'), features.rt.mode, True))
        process.start()
        child.close()
        try:
            for case in cases:
                policy.case = case
                policy.expected_start = None
                policy.first_native = None
                receipts = {}
                for arm in ARMS:
                    dest = out / case['case_id'] / arm
                    dest.mkdir(parents=True)
                    policy.dest, policy.arm_under_test = dest, arm
                    result = old.run_trial(policy, process, parent, dict(case=case, canonical_start=None), dest)
                    receipt = rollout_smoke.verify(dest, case, result)
                    trace_path = dest / 'action_trace.jsonl'
                    trace = [json.loads(line) for line in trace_path.read_text().splitlines()]
                    assert policy.first == policy.expected_start
                    if arm == 'native':
                        policy.first_native = trace[0]['action_sha256']
                    receipt.update(choice=policy.choice, trace=panel.sha(trace_path), start=policy.first)
                    receipts[arm] = receipt
                route = receipts['router']
                chosen = receipts[route['choice']]
                assert all(route[key] == chosen[key] for key in ('start', 'trace', 'executed_actions_sha256'))
                assert all(row['start'] == route['start'] for row in receipts.values())
                rows.append(dict(case=case['case_id'], arms=receipts))
                print('verified expanded transport', case['case_id'], case['category'], flush=True)
        finally:
            if process.is_alive():
                try:
                    parent.send(('stop',))
                except OSError:
                    pass
            parent.close()
            process.join(12)
            if process.is_alive():
                process.terminate()
                process.join(12)
        features.verify()
    assert len(rows) == 3
    panel.write(out / 'verified.json', dict(job=allocation, plan=panel.sha(LOCK), source=panel.sha(Path(__file__)),
                renderer=panel.sha(Path(rollout_smoke.__file__).with_name('rollout.py')), rows=rows,
                fixtures=list(FIXTURES), short_action_trials=9, scoreable_rollouts=0, heldout_cases=0, optimizer_updates=0))


if __name__ == '__main__':
    main()
