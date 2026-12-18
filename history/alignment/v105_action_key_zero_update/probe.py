"""Full-C0 actual-key integration and group gradients; zero optimizer steps."""
import io
import json
import os
from pathlib import Path
import random
import time
import traceback
import numpy as np
import torch

from v33.common import ROOT, SHARED, allocation, digest, now, sha, write
from v6.data import Windows
from v6.checkpoint import rng, restore_rng
from v34.verify_training import same_values
from v67_arps.utils import fingerprint, snapshot
from v98_native_relation_qualification.runtime import optimizer
from v103_action_key_relation.capture import observe, replay
from v104_action_key_runtime.runtime import Runtime
from v104_action_key_runtime.objective import key_relation_loss
from v104_action_key_runtime.validation import validate
from v84_head_fit.checkpoint import payload, load as strict_load

BASE = Path(__file__).parent
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v105_action_key_zero_update'


def norm(values, indices=None):
    chosen = range(len(values)) if indices is None else indices
    terms = [values[i].float().square().sum() for i in chosen if values[i] is not None]
    return float(torch.stack(terms).sum().sqrt()) if terms else 0.


def cosine(a, b, indices):
    na, nb = norm(a, indices), norm(b, indices)
    if na == 0 or nb == 0:
        return None
    terms = [(a[i].float() * b[i].float()).sum() for i in indices if a[i] is not None and b[i] is not None]
    return float(torch.stack(terms).sum()) / (na * nb) if terms else 0.


def combined_norm(action, video, auxiliary, weight):
    terms = []
    for a, v, x in zip(action, video, auxiliary):
        entries = [g.float() * scale for g, scale in [(a, 1.), (v, 1.), (x, weight)] if g is not None]
        if entries:
            terms.append(sum(entries).square().sum())
    return float(torch.stack(terms).sum().sqrt()) if terms else 0.


def groups(rt, named):
    definitions = dict(video_LoRA={id(p) for p in rt.e.transformer.parameters() if p.requires_grad},
        bridges={id(p) for p in rt.model.action_model.bridge.parameters() if p.requires_grad},
        action_QV_LoRA={id(p) for p in rt.model.action_model.native.parameters() if p.requires_grad})
    result = {name: [i for i, (_, p) in enumerate(named) if id(p) in ids] for name, ids in definitions.items()}
    all_indices = [i for values in result.values() for i in values]
    assert len(all_indices) == len(set(all_indices)) == len(named)
    assert set(all_indices) == set(range(len(named))) and all(result.values())
    return result


def status(phase, count=0):
    write(BASE / 'GPU_status.json', dict(status='running', phase=phase,
          GPU_job=os.environ['SLURM_JOB_ID'], completed_train_windows=count, optimizer_updates=0))


def checked_plan():
    p = json.loads((BASE / 'plan.json').read_text())
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    for name, expected in p['sources'].items():
        assert sha(ROOT / name) == expected, name
    receipt = json.loads((BASE / 'CPU_completed.json').read_text())
    assert receipt['plan_sha256'] == p['identity_sha256']
    return p


def main():
    resources = allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked_plan()
    out = ASSETS / ('GPU_' + os.environ['SLURM_JOB_ID'])
    assert not out.exists()
    out.mkdir(parents=True)
    snapshot(out, p)
    random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    status('wholeC0_loading')
    rt = Runtime(out / 'runtime', 'future', seed=0, inference=False)
    initial = fingerprint(rt.model)
    reference = json.loads((ROOT / 'alignment/v103_action_key_relation/GPU_completed.json').read_text())
    old = json.loads(Path(reference['result']).read_text())
    assert initial == old['initial_common_trainables_sha256']
    named = [(name, parameter) for name, parameter in rt.model.named_parameters() if parameter.requires_grad]
    params = [q for _, q in named]
    assert all(q.dtype == torch.float32 for q in params)
    group_indices = groups(rt, named)
    opt = optimizer(rt)
    assert not opt.state
    train = Windows('train')
    gradients, parities = [], []
    largest_old_difference = 0.
    started = time.monotonic()
    for sample in p['samples']['train']:
        index = sample['index'];item = train.get(index)
        assert train.spec(index) == sample['spec']
        qualified = index in p['action_parity_train_indices']
        if qualified:
            before_action = rt.predict_action(item['current'], 81)
        rt.train_mode()
        torch.cuda.reset_peak_memory_stats()
        tick = time.monotonic()
        saved_rng = rng()
        targets = rt.teacher.targets(item, train)
        assert same_values(saved_rng, rng())
        current, future, valid, _ = targets
        assert bool(valid[0, 0])
        features, mapping = rt.action_conditioning_pass(item['current'], 900 + index)
        assert not mapping['GT_future_in_condition']
        assert mapping['latent_rgb_groups'] == [[0], [2, 4, 6, 8]]
        memories = rt.memories(features, item['current'])
        torch.manual_seed(500000 + index);torch.cuda.manual_seed_all(500000 + index)
        with observe(rt.model.action_model) as observations:
            action = rt.action_loss(memories, item)
        keys = rt._action_key_outputs
        projected = replay(rt.model.action_model, observations)
        replayed = {i: projected[i, 'k'] for i in range(8)}
        assert all(torch.equal(keys[i], replayed[i]) for i in range(8))
        actual_future = rt.auxiliary(features, targets)
        assert rt._action_key_outputs is None
        replay_future = key_relation_loss(replayed, current, future[:, 0], valid[:, 0], 'future')
        actual_current = key_relation_loss(keys, current, future[:, 0], valid[:, 0], 'current')
        assert torch.equal(actual_future, replay_future)
        ha = torch.autograd.grad(actual_future, features[17], retain_graph=True)[0]
        hb = torch.autograd.grad(replay_future, features[17], retain_graph=True)[0]
        hdelta = ha.float() - hb.float()
        relative_L2 = float(hdelta.norm() / ha.float().norm().clamp_min(1e-12))
        hcos = float(torch.nn.functional.cosine_similarity(ha.float().flatten(), hb.float().flatten(), dim=0))
        assert relative_L2 <= p['H17_gradient_relative_L2_maximum']
        assert hcos >= p['H17_gradient_cosine_minimum']
        expected = next(r for r in old['samples'] if r['split'] == 'train' and r['index'] == index)
        difference = abs(float(actual_future.detach()) - expected['key_KL'])
        largest_old_difference = max(largest_old_difference, difference)
        assert difference <= p['old_C0_KL_absolute_tolerance']
        ga = torch.autograd.grad(action, params, retain_graph=True, allow_unused=True)
        gf = torch.autograd.grad(actual_future, params, retain_graph=True, allow_unused=True)
        gc = torch.autograd.grad(actual_current, params, allow_unused=True)
        assert all(gf[i] is None and gc[i] is None for i in group_indices['action_QV_LoRA'])
        assert norm(gf, group_indices['video_LoRA']) > 0 and norm(gf, group_indices['bridges']) > 0
        field_grad = ha.reshape(1, 2, 14, 2, 14, -1)
        row = dict(index=index, sample=item['key'], task_index=item['task_index'], episode_index=item['episode_index'],
            action_FM=float(action.detach()), future_key_KL=float(actual_future.detach()),
            current_key_KL=float(actual_current.detach()), old_v103_future_KL_difference=difference,
            actual_K_outputs_equal_replay=True, actual_H17_gradient_parity_passed=True,
            actual_H17_gradient_exact=torch.equal(ha, hb),
            H17_gradient_relative_L2=relative_L2, H17_gradient_cosine=hcos,
            H17_gradient_maximum_absolute_difference=float(hdelta.abs().max()),
            future_aux_to_current_H17=float(field_grad[:, 0].float().norm()),
            future_aux_to_future_H17=float(field_grad[:, 1].float().norm()))
        assert row['future_aux_to_current_H17'] > 0 and row['future_aux_to_future_H17'] > 0
        # Free the complete actor/video-conditioning graph before video FM.
        del keys, projected, replayed, observations, memories, features, targets
        del current, future, valid, action, actual_future, actual_current, replay_future, ha, hb, field_grad, hdelta
        if bool(item['future_valid'].all()):
            video = rt.video_training_pass(item['current'], item['future_rgb'], 110000 + index)
            assert bool(torch.isfinite(video))
            gv = torch.autograd.grad(video, params, allow_unused=True)
            row['video_FM'] = float(video.detach())
            del video
        else:
            gv = tuple(None for _ in params)
            row['video_FM'] = None
        for values in [ga, gf, gc, gv]:
            assert all(bool(torch.isfinite(g).all()) for g in values if g is not None)
        row['groups'] = {name: dict(action_norm=norm(ga, ids), future_aux_norm=norm(gf, ids),
            current_aux_norm=norm(gc, ids), video_norm=norm(gv, ids),
            action_future_aux_cosine=cosine(ga, gf, ids), action_current_aux_cosine=cosine(ga, gc, ids))
            for name, ids in group_indices.items()}
        zero_aux = tuple(None for _ in params)
        baseline_norm = combined_norm(ga, gv, zero_aux, 0.)
        future_norm = combined_norm(ga, gv, gf, p['diagnostic_weight_only'])
        current_norm = combined_norm(ga, gv, gc, p['diagnostic_weight_only'])
        row['diagnostic_weight_only'] = p['diagnostic_weight_only']
        row['computed_combined_gradient_norms'] = dict(no_aux=baseline_norm, future_aux=future_norm, current_aux=current_norm)
        row['computed_clip_estimates_not_actual_updates'] = {name: min(1., 1. / (value + 1e-6))
            for name, value in row['computed_combined_gradient_norms'].items()}
        row['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        row['seconds'] = time.monotonic() - tick
        gradients.append(row)
        del ga, gf, gc, gv, zero_aux
        assert all(q.grad is None for q in params) and not opt.state
        if qualified:
            after_action = rt.predict_action(item['current'], 81)
            assert np.array_equal(before_action, after_action)
            teacher = rt.teacher;rt.teacher = None
            try:
                without_teacher = rt.predict_action(item['current'], 81)
            finally:
                rt.teacher = teacher
            assert np.array_equal(after_action, without_teacher)
            assert rt.model.action_model.routing_trace == list(range(8)) * 4
            parities.append(dict(index=index, before_after_loss_physical_actions_exact=True,
                teacher_removed_physical_actions_exact=True, physical_action_shape=list(after_action.shape),
                native_eight_readers_four_steps=True))
            del before_action, after_action, without_teacher
        status('wholeC0_actual_keys_and_all_group_gradients', len(gradients))
        print('ZERO_UPDATE_GROUP_GRADIENTS', index, row['future_key_KL'], flush=True)
    status('new_runtime_clean_validation20', len(gradients))
    val = Windows('validation')
    indices = [r['index'] for r in p['samples']['validation']]
    measured = validate(rt, val, indices)
    assert measured['windows'] == 20 and measured['episodes'] == 10
    assert len(measured['all_reader_key_metrics']) == 16 and rt._action_key_outputs is None
    for row in measured['samples']:
        expected = next(r for r in old['samples'] if r['split'] == 'validation' and r['index'] == row['index'])
        for metric in row['key_metrics'] or []:
            ref = next(r for r in expected['metrics'] if r['kind'] == 'k' and r['reader'] == metric['reader'] and r['view'] == metric['view'])
            assert abs(metric['future_KL'] - ref['future_KL']) <= p['old_C0_KL_absolute_tolerance']
            assert abs(metric['repeat_student_future_KL'] - ref['repeat_current_KL']) <= p['old_C0_KL_absolute_tolerance']
    write(out / 'validation20.json', measured)
    assert fingerprint(rt.model) == initial and not opt.state
    status('RAM_parameter_only_restore_no_optimizer', len(gradients))
    current = val.get(0)['current']
    before = rt.predict_action(current, 81)
    saved_rng = rng()
    state = payload(rt, opt, 0, train.coverage_report(), p, include_optimizer=False)
    stream = io.BytesIO();torch.save(state, stream);del state
    parameter = next(q for name, q in named if 'action_model.native.' in name and '.to_v.' in name and name.endswith('lora_B'))
    with torch.no_grad():
        parameter.reshape(-1)[0].add_(.1)
    assert fingerprint(rt.model) != initial
    mutated = rt.predict_action(current, 81)
    stream.seek(0);strict_load(stream, rt, p, opt=None);restore_rng(saved_rng)
    restored = rt.predict_action(current, 81)
    assert fingerprint(rt.model) == initial and np.array_equal(before, restored)
    assert not opt.state and all(q.grad is None for q in params)
    roundtrip = dict(parameters_exact=True, physical_actions_restored_exact=True,
        mutation_changed_physical_actions=not np.array_equal(before, mutated),
        serialized_bytes=stream.getbuffer().nbytes, persisted_checkpoint=False,
        optimizer_state_restore='not run: no optimizer updates/moments exist', next_optimizer_update_replay='not run')
    del stream
    checked_plan()
    assets_bytes = sum(path.stat().st_size for path in out.rglob('*') if path.is_file() and not path.is_symlink())
    assert assets_bytes <= p['maximum_new_Shared_bytes']
    result = dict(status='completed_wholeC0_zero_update_actual_key_integration_GPU_pending_CPU', utc=now(),
        GPU_job=os.environ['SLURM_JOB_ID'], plan_sha256=p['identity_sha256'], resources=resources,
        common_initial_trainables_sha256=initial, trainables_unchanged=True,
        trainable_group_tensors={name: len(ids) for name, ids in group_indices.items()},
        actual_key_gradients=gradients, physical_action_parities=parities, validation=str(out / 'validation20.json'),
        validation_sha256=sha(out / 'validation20.json'), parameter_only_RAM_restore=roundtrip,
        maximum_train_KL_difference_from_old_v103=largest_old_difference,
        teacher_cost=rt.teacher.cost(), elapsed_measurement_seconds=time.monotonic() - started,
        new_Shared_asset_bytes_before_completion_receipt=assets_bytes, optimizer_updates=0, new_policy_checkpoints=0,
        new_rollouts=0, policy_training_admitted=False, full_nonzero_optimizer_restore='not run')
    write(out / 'completed.json', result)
    final_bytes = sum(path.stat().st_size for path in out.rglob('*') if path.is_file() and not path.is_symlink())
    assert final_bytes <= p['maximum_new_Shared_bytes']
    write(BASE / 'GPU_completed.json', dict(status=result['status'], result=str(out / 'completed.json'),
          sha256=sha(out / 'completed.json'), actual_Shared_regularfile_bytes_after_completion=final_bytes))
    status('GPU_zero_update_completed_pending_CPU', len(gradients))
    print('WHOLE_C0_ZERO_UPDATE_COMPLETE_NO_TRAINING', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        write(BASE / ('failed_' + os.environ.get('SLURM_JOB_ID', 'unknown') + '.json'),
              dict(status='failed_zero_update_integration', error=traceback.format_exc(),
                   optimizer_updates=0, new_rollouts=0))
        raise
