"""Exercise the actual core's output constructor on CPU for both model modes."""
from argparse import Namespace
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from v33.common import now, write
from v6 import train as core
from .execution_v2 import BASE, execution_plan, location


class CapturedConstructor(Exception):
    pass


def main():
    identity = execution_plan(); evidence = []
    for arm, mode in [('scratch_baseline', 'multilayer_baseline'), ('full_head_theia', 'agra_theia')]:
        for target in [30000, 40000, 50000]:
            planned = location(arm, target)
            actual = []

            def capture(destination, actual_mode, seed):
                assert actual_mode == mode and seed == 0
                actual.append(Path(destination)); raise CapturedConstructor()

            with tempfile.TemporaryDirectory(prefix='researcher_v42_path_') as directory:
                temporary = Path(directory)
                with patch.object(core, 'BASE', temporary), patch.object(core, 'Runtime', capture), \
                     patch.object(core.torch.cuda, 'empty_cache', lambda: None), \
                     patch.object(core.torch.cuda, 'manual_seed_all', lambda *_args: None):
                    try:
                        core.run(Namespace(label=planned.parents[1].name, seed=0, updates=target,
                            small_fit=False, resume=None, weight=.1), mode)
                    except CapturedConstructor:
                        pass
                assert len(actual) == 1 and actual[0].relative_to(temporary) == planned.relative_to(BASE)
                evidence.append(dict(arm=arm, target=target, actual_core_relative_path=str(actual[0].relative_to(temporary)),
                    adapter_relative_path=str(planned.relative_to(BASE))))
    write(BASE / 'execution_v2_preflight.json', dict(status='completed', utc=now(),
        execution_v2_plan_sha256=identity['identity_sha256'], actual_core_output_paths_exercised=evidence,
        six_actual_core_paths_match=True, GPU_computation=False, model_constructor_intercepted_before_loading=True,
        scope='bookkeeping regression test, not a model/rollout test'))


if __name__ == '__main__':
    main()
