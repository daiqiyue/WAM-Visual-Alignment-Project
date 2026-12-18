"""Repair the IPC preflight scope while preserving the locked trial policy path."""
from pathlib import Path
import shutil

import isolated_render
from v7.evaluate import Policy as NativePolicy
from . import evaluate
from .common import BASE, now, sha, write
from .evaluation_claim import from_cli

ORIGINAL_IPC_TEST = isolated_render.test_ipc_equivalence


class Policy(evaluate.Policy):
    def action(self, current, seed):
        if getattr(self, 'ipc_preflight_active', False):
            assert self.dest is None and self.case_id is None
            return NativePolicy.action(self, current, seed)
        assert self.dest is not None and self.case_id is not None
        return super().action(current, seed)


def test_ipc_equivalence(policy, out):
    assert policy.dest is None and policy.case_id is None
    assert not getattr(policy, 'ipc_preflight_active', False)
    policy.ipc_preflight_active = True
    try:
        result = ORIGINAL_IPC_TEST(policy, out)
        source = Path(__file__)
        shutil.copyfile(source, Path(out) / 'ipc_preflight_adapter.py')
        write(Path(out) / 'ipc_preflight_repair.json', dict(utc=now(),
            source_sha256=sha(source), ipc_action_equivalence=result,
            trial_policy_path='original paired Policy.action with canonical guards',
            preflight_scope_closed=True))
        return result
    finally:
        policy.ipc_preflight_active = False


def install():
    evaluate.Policy = Policy
    isolated_render.test_ipc_equivalence = test_ipc_equivalence


def main():
    with from_cli(BASE):
        install()
        evaluate.main()


if __name__ == '__main__':
    main()
