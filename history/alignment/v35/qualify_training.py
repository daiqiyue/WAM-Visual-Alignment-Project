"""Three independent C0 smoke runs, zero-correction parity, and exact restore."""
from argparse import Namespace
import json
from pathlib import Path
import shutil
import torch

from v6 import train as core
from v6.storage import checkpoint_destination
from v7.train import optimizer
from v34.common import ROOT, allocation, digest, load_plan, now, sha, write
from v34 import safe_storage
from v34.train import build_runtime
from v34.verify_training import same_values
from .train import update

BASE = ROOT / 'alignment/v35'


def main():
    plan = json.loads((BASE / 'training_qualification_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    allocation()
    safe_storage.BASE = BASE
    safe_storage.storage_check(1_000_000_000)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    core.BASE = BASE
    core.optimizer_for = optimizer
    core.write = write
    original_save = core.save

    def save(path, runtime, opt, step, coverage):
        safe_storage.storage_check(150_000_000)
        return original_save(path, runtime, opt, step, coverage)

    core.save = save
    for variant in ['native', 'zero', 'projected']:
        label = f'{variant}_smoke16_attempt0'
        out = BASE / 'outputs' / label / 'warm_theia/seed0'

        def factory(destination, mode, seed):
            assert seed == 0 and mode == 'warm_theia'
            runtime = build_runtime(destination, 'cross_view', load_plan('training_plan.json'))
            runtime.initialization.update(v35_variant=variant, v35_plan_sha256=plan['identity_sha256'])
            write(Path(destination) / 'initialization.json', runtime.initialization)
            for path in plan['sources']:
                target = Path(destination) / 'source_snapshot_complete' / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / path, target)
            target = checkpoint_destination(Path(destination) / 'smoke_actions.npy')
            (Path(destination) / 'smoke_actions.npy').symlink_to(target)
            return runtime

        restored = []

        def checked_update(runtime, data, item, index, opt, weight=.1, diagnostic=False):
            if variant == 'native':
                row = runtime.v34_previous_method.update(runtime, data, item, index, opt, weight, diagnostic)
            else:
                row = update(runtime, data, item, index, opt, weight, diagnostic,
                             enabled=variant == 'projected')
            if index >= 16:
                fields = ['sample', 'action_loss', 'alignment_loss', 'auxiliary_loss', 'video_loss', 'grad_norm']
                restored.append({key: row[key] for key in fields})
                if len(restored) == 2:
                    assert restored[0] == restored[1]
                    write(out / 'all_loss_restore.json', dict(passed=True, fields=restored[0]))
            return row

        core.Runtime, core.update = factory, checked_update
        core.run(Namespace(label=label, seed=0, updates=16, resume=None, small_fit=False, weight=.1), 'warm_theia')
    states, logs = {}, {}
    for variant in ['native', 'zero', 'projected']:
        out = BASE / 'outputs' / f'{variant}_smoke16_attempt0' / 'warm_theia/seed0'
        status = json.loads((out / 'status.json').read_text())
        assert status['status'] == 'completed' and status['resume_test']['passed']
        assert status['inference_test']['exact_repeat']
        states[variant] = torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
        logs[variant] = [json.loads(line) for line in (out / 'updates.jsonl').read_text().splitlines()]
    for key in ['parameters', 'optimizer', 'rng', 'coverage', 'sources']:
        assert same_values(states['native'][key], states['zero'][key]), key
    fields = ['step', 'sample', 'action_loss', 'alignment_loss', 'auxiliary_loss', 'video_loss', 'grad_norm']
    assert [{key: row[key] for key in fields} for row in logs['native']] == [
        {key: row[key] for key in fields} for row in logs['zero']]
    assert not same_values(states['zero']['parameters'], states['projected']['parameters'])
    assert any(row['projection']['applied_coefficient'] < 0 for row in logs['projected'])
    result = dict(status='completed', utc=now(), plan_sha256=plan['identity_sha256'],
        native_zero_exact_parameters_optimizer_rng=True, native_zero_exact_update_fields=True,
        projected_parameters_differ=True, all_three_restore_and_inference_passed=True,
        main_optimizer_updates=48, restore_probe_updates=6, rollouts=0,
        source_sha256=sha(__file__))
    write(BASE / 'training_qualification.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
