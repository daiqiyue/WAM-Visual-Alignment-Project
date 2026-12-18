"""Four independent C0 smoke runs: native, bypass, online and distilled."""
from argparse import Namespace
import json
from pathlib import Path
import shutil
import torch

from v6 import train as core
from v6.checkpoint import rng
from v6.storage import checkpoint_destination
from v7.train import optimizer
from v10.runtime import WarmRuntime
from v33.common import ROOT, allocation, digest, now, sha, write
from v34 import safe_storage
from v34.verify_training import same_values
from .runtime import Runtime
from .train import update

BASE = ROOT / 'alignment/v36'
VARIANTS = ['native', 'zero', 'online_current', 'distilled_current']


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_copy(v) for v in value)
    return value


def main():
    allocation()
    plan = json.loads((BASE / 'training_qualification_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    probe = json.loads((BASE / 'probe_result.json').read_text())
    assert sha(BASE / 'probe_result.json') == plan['probe_result_sha256']
    assert probe['status'] == 'completed' and probe['all_native_action_and_loss_checks_passed']
    safe_storage.BASE = BASE
    safe_storage.storage_check(2_000_000_000)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    core.BASE, core.optimizer_for = BASE, optimizer
    original_update, original_save, original_write = core.update, core.save, core.write

    def save(path, runtime, opt, step, coverage):
        safe_storage.storage_check(200_000_000)
        return original_save(path, runtime, opt, step, coverage)

    def correct_write(path, value):
        if path.name == 'protocol.json':
            value.update(head_lr=1e-5, video_or_method_lr=1e-5,
                action_update='published frozen base plus existing rank8 LoRA/readers',
                v36_qualification_plan_sha256=plan['identity_sha256'])
        original_write(path, value)

    core.save, core.write = save, correct_write
    summaries = {}
    runs = [(variant, variant, 16, False) for variant in VARIANTS]
    runs += [(source + '_smallfit128', source, 128, True)
             for source in ['online_current', 'distilled_current']]
    for variant, source, limit, small_fit in runs:
        label = (f'{source}_smallfit128_attempt0' if small_fit else f'{variant}_smoke16_attempt0')
        out = BASE / 'outputs' / label / 'warm_theia/seed0'

        def factory(destination, mode, seed):
            assert seed == 0 and mode == 'warm_theia'
            if source == 'native':
                runtime = WarmRuntime(destination, mode, seed, inference=False, alignment_layer=17)
            else:
                runtime = Runtime(destination, 'online_current' if source == 'zero' else source, seed)
                if source == 'zero':
                    runtime.current_source = 'native_probe'
            runtime.initialization.update(v36_qualification_variant=variant,
                v36_qualification_plan_sha256=plan['identity_sha256'])
            write(Path(destination) / 'initialization.json', runtime.initialization)
            write(Path(destination) / 'v36_plan.json', plan)
            initial = {n: p.detach().cpu().clone() for n, p in runtime.model.named_parameters() if p.requires_grad}
            runtime.v36_initial_readout = {n: p for n, p in initial.items() if n.startswith('current_semantic_readout.')}
            assert all('lora_' in n or n.startswith(('action_model.bridge.', 'alignment_projector.',
                       'current_semantic_readout.')) for n in initial)
            write(Path(destination) / 'v36_parameter_audit.json', dict(
                trainable_parameters=sum(p.numel() for p in runtime.model.parameters() if p.requires_grad),
                teacher_frozen=not any(p.requires_grad for p in runtime.teacher.model.parameters()),
                trainable_names=list(initial), video_trainable=runtime.video_trainable))
            for path in plan['sources']:
                target = Path(destination) / 'source_snapshot_complete' / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / path, target)
            target = checkpoint_destination(Path(destination) / 'smoke_actions.npy')
            (Path(destination) / 'smoke_actions.npy').symlink_to(target)
            return runtime

        restores = []

        def checked_update(runtime, data, item, index, opt, weight=.1, diagnostic=False):
            row = (original_update(runtime, data, item, index, opt, weight, diagnostic=False)
                   if source == 'native' else update(runtime, data, item, index, opt, weight, diagnostic))
            if index >= limit:
                record = dict(fields={key: row[key] for key in
                    ['sample', 'action_loss', 'alignment_loss', 'video_loss', 'grad_norm']},
                    optimizer=cpu_copy(opt.state_dict()), rng=cpu_copy(rng()))
                restores.append(record)
                if len(restores) == 2:
                    assert same_values(restores[0], restores[1])
                    write(out / 'all_state_restore.json', dict(passed=True,
                        fields=record['fields'], optimizer_exact=True, RNG_exact=True))
            return row

        core.Runtime, core.update = factory, checked_update
        core.run(Namespace(label=label, seed=0, updates=limit,
                           resume=None, small_fit=small_fit, weight=.1), 'warm_theia')
        state = json.loads((out / 'status.json').read_text())
        assert state['status'] == 'completed' and state['resume_test']['passed']
        assert state['inference_test']['exact_repeat']
        if small_fit:
            assert state['small_fit']['improved'], (source, state['small_fit'])
        summaries[variant] = state
    states = {variant: torch.load(BASE / 'outputs' / f'{variant}_smoke16_attempt0/warm_theia/seed0/latest.pt',
                                  map_location='cpu', weights_only=False) for variant in VARIANTS}
    native, zero = states['native'], states['zero']
    assert set(zero['parameters']) - set(native['parameters']) == {
        n for n in zero['parameters'] if n.startswith('current_semantic_readout.')}
    assert same_values(native['parameters'], {n: zero['parameters'][n] for n in native['parameters']})
    assert same_values(native['rng'], zero['rng']) and same_values(native['coverage'], zero['coverage'])
    for index, name in enumerate(native['parameters']):
        assert same_values(native['optimizer']['state'].get(index), zero['optimizer']['state'].get(index)), name
    logs = {v: [json.loads(line) for line in (BASE / 'outputs' / f'{v}_smoke16_attempt0/warm_theia/seed0/updates.jsonl').read_text().splitlines()]
            for v in VARIANTS}
    fields = ['step', 'sample', 'action_loss', 'alignment_loss', 'video_loss', 'grad_norm']
    assert [{k: r[k] for k in fields} for r in logs['native']] == [{k: r[k] for k in fields} for r in logs['zero']]
    for source in ['online_current', 'distilled_current']:
        readout = {n: p for n, p in states[source]['parameters'].items() if n.startswith('current_semantic_readout.')}
        zero_readout = {n: p for n, p in zero['parameters'].items() if n.startswith('current_semantic_readout.')}
        assert not same_values(readout, zero_readout)
        assert all(r['readout_gradient_norm'] > 0 for r in logs[source])
    report = dict(status='completed', utc=now(), plan_sha256=plan['identity_sha256'],
        native_bypass_exact_common_parameters_optimizer_rng=True, native_bypass_exact_updates=True,
        all_four_restore_and_native_inference_passed=True, both_readouts_receive_action_gradient_and_update=True,
        both_small_fit_action_losses_improved=True,
        small_fit={source: summaries[source + '_smallfit128']['small_fit']
                   for source in ['online_current', 'distilled_current']},
        main_optimizer_updates=320, restore_probe_updates=12, rollouts=0,
        variants={v: dict(updates=s['updates_completed'], status=s['status']) for v, s in summaries.items()},
        source_sha256=sha(__file__))
    write(BASE / 'training_qualification.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
