"""Recheck all three frozen policies, with exact matched first inputs."""

import json
import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from research_week_20261204.scene_retrieval_alignment import direct as old
from research_week_20261204.scene_retrieval_alignment import full_panel as panel
from .appearance import evaluate, pack
from .development import LOCK, contract, located


HERE = Path(__file__).resolve().parent
ARMS = ('native', 'retrieval', 'router')


class PairedPolicy(old.ApproachPolicy):
    def reset(self):
        self.first = None
        self.choice = None
        self.decision_score = None
        return super().reset()

    def action(self, current, seed):
        if not self.calls:
            fields = ('image_sha256', 'wrist_sha256', 'proprio_sha256')
            values = (current.image, current.wrist_image, current.proprio)
            self.start = dict(zip(fields, map(old.array_hash, values)), instruction=current.instruction)
            self.physics = old.array_hash(np.load(self.dest/'initial_sim_state.npy', allow_pickle=False))
            guard = panel.read(self.dest/'raw_initial_state_guard.json')
            assert guard['passed']
            self.raw = guard['canonical_float64_sha256']
            self.first = dict(observation=self.start, physics=self.physics, raw=self.raw)
            assert self.first == self.expected_start, (self.dest, 'mismatched first policy input')
            if self.arm_under_test == 'router':
                self.decision_score = evaluate(values[:2], self.params[str(self.names[current.instruction])])
                self.choice = 'retrieval' if self.decision_score > self.threshold else 'native'
            else:
                self.choice = self.arm_under_test
        if self.choice == 'native':
            return old.Policy.action(self, current, seed)
        assert self.choice == 'retrieval'
        return super().action(current, seed)


def run_case(c, policy, pipe, renderer, out):
    cid = c['case_id']
    ref = c['reference']
    src = Path(ref['metadata']).parent
    assert all(panel.sha(src/p) == h for p, h in c['start_files'].items())
    native_action = json.loads((src/'action_trace.jsonl').read_text().splitlines()[0])['action_sha256']
    prior_router = located(c)
    assert prior_router is not None
    _, retrieval = panel.locate(c)
    policy.expected_start = dict(observation=panel.read(src/'first_input.json'),
                                 physics=old.array_hash(np.load(src/'initial_sim_state.npy', allow_pickle=False)),
                                 raw=panel.read(src/'raw_initial_state_guard.json')['canonical_float64_sha256'])
    policy.first_native = native_action
    expected = dict(native=(ref['executed_action_array_sha256'], ref['success']),
                    retrieval=(retrieval['actions'], retrieval['success']),
                    router=(prior_router['assets']['actions.npy'], prior_router['success']))
    results = {}
    for arm in ARMS:
        dest = out/cid/arm
        dest.mkdir(parents=True)
        policy.dest = dest
        policy.arm_under_test = arm
        result = old.run_trial(policy, renderer, pipe, c['spec'], dest)
        assert result['status'] == 'completed' and result['success'] is not None
        assert result['reset_and_all_chunk_seeds_verified'] and policy.first == policy.expected_start
        action = panel.sha(dest/'actions.npy')
        assert (action, int(result['success'])) == expected[arm]
        results[arm] = dict(arm=arm, selected=policy.choice, score=policy.decision_score, first=policy.first,
                            steps=result['steps'], success=int(result['success']), actions=action,
                            metadata=panel.sha(dest/'metadata.json'))
        print(cid, arm, policy.choice, result['steps'], flush=True)
    selected = results['router']['selected']
    assert selected == prior_router['choice'] and results['router']['actions'] == results[selected]['actions']
    return dict(case=cid, category=c['category'], results=results)


@torch.no_grad()
def smoke():
    lock, plan = contract(), panel.checked_lock()
    alloc = old.live_allocation()
    checked = old.checked_renderer(old.CONTRACT)['identity_sha256']
    assert checked == panel.read(panel.BASE/'plan.json')['renderer']
    cases = [next(c for c in plan['cases'] if c['category'] == cat) for cat in panel.CATEGORIES]
    out = HERE/f"fresh_smoke_{alloc['JobId']}"
    out.mkdir()
    weights = panel.read(Path(lock['weights']))
    models = panel.read(Path(plan['models']))
    cameras = panel.read(Path(plan['calibration']))['camera_calibration']
    names = panel.read(Path(plan['names']))['instruction_map']
    banks = {}
    for task in range(10):
        split, banks[task] = old.load(task)
        assert split['names'] == [v['name'] for v in models[str(task)]]
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    rows = []
    with TemporaryDirectory() as tmp:
        ext = old.Extractor(Path(tmp)/'runtime')
        checkpoint = panel.read(panel.W/'motion_direct/lock.json')['checkpoint_sha256']
        assert ext.point['receipt']['sha256'] == checkpoint
        policy = PairedPolicy(ext, models, cameras, banks, names)
        policy.arm = 'base'
        policy.threshold = weights['threshold']
        policy.params = {key: pack(model) for key, model in weights['models'].items()}
        ctx = mp.get_context('spawn')
        for suite in ('clean', 'plus'):
            root = out/suite
            root.mkdir()
            parent, child = ctx.Pipe()
            renderer = ctx.Process(target=old.numerical_renderer, args=(child, suite, str(root), ext.rt.mode))
            renderer.start()
            child.close()
            try:
                for c in cases:
                    if c['suite'] == suite:
                        rows.append(run_case(c, policy, parent, renderer, root))
            finally:
                if renderer.is_alive():
                    parent.send(('stop',))
                parent.close()
                renderer.join(12)
                if renderer.is_alive():
                    renderer.terminate()
                    renderer.join()
        ext.verify()
    assert len(rows) == 4
    panel.write(out/'verified.json', dict(job=alloc['JobId'], renderer=checked, checkpoint=checkpoint,
                                        development_lock=panel.sha(LOCK), audit_code=panel.sha(Path(__file__)),
                                        rows=rows, old_case_rollouts=12, fresh_case_rollouts=0))


if __name__ == '__main__':
    if sys.argv[1:] != ['smoke']:
        sys.exit('Only the preflight on exposed cases is enabled.')
    smoke()
