"""Fit matched native-policy smoke arms on paired future-noise action consistency."""

from argparse import ArgumentParser
import io
import json
import math
import os
from pathlib import Path
import random
from statistics import mean

import numpy as np
import torch

from v6.data import Windows
from v33.common import ROOT, allocation, digest, now, sha, write
from v67_arps.utils import fingerprint
from v84_head_fit.checkpoint import load as load_raw, payload
from v92_checkpoint_io.checkpoint import load
from v98_native_relation_qualification.qualify import state
from v98_native_relation_qualification.runtime import Runtime, optimizer
from v100_native_relation_evaluation.inference import pinned_model
from v107_action_key_main.common import assert_training_allowed
from v124_future_noise_medoid.consensus import DRAW_OFFSETS, normalized_actions
from v34.verify_training import same_values


BASE = Path(__file__).resolve().parent
PLAN = BASE / 'plan.json'
STEPS = 32
WEIGHT = 0.1
START = 5000
ARMS = ('matched_fm', 'consistency')


def read(path):
    return json.loads(Path(path).read_text())


def consistency_loss(left, right, mask):
    # The demonstration loss continues to supervise every valid action coordinate.
    valid = mask[..., :6]
    return ((left[..., :6].float() - right[..., :6].detach().float()).square() * valid).sum() / valid.sum()


def self_test():
    a = torch.tensor([[[2., 7., 0., 0., 0., 0., 9.]]], requires_grad=True)
    b = torch.zeros_like(a, requires_grad=True)
    mask = torch.tensor([[[1., 0., 0., 0., 0., 0., 1.]]])
    loss = consistency_loss(a, b, mask)
    loss.backward()
    assert loss.item() == 4. and a.grad.tolist() == [[[4., 0., 0., 0., 0., 0., 0.]]] and b.grad is None
    assert float(consistency_loss(b, b, mask).detach()) == 0.
    return dict(positive_continuous_error=True, blocked_teacher_gradient=True, ignored_masked_and_gripper=True)


def freeze():
    assert not PLAN.exists()
    _, model = pinned_model('none')
    screen = ROOT / 'alignment/v124_future_noise_medoid/plan.json'
    old = read(screen)
    assert old['checkpoint_sha256'] == model['sha256'] and model['step'] == START
    val = Windows('validation')
    # One held-out episode per task, two windows within the episode.
    indices = [index for index in old['validation_indices'] if val.spec(index)['episode_index'] in
               {group[0]['episode_index'] for group in val.groups.values()}]
    assert len(indices) == 20 and len({val.spec(i)['episode_index'] for i in indices}) == 10
    sources = (Path(__file__), BASE / 'QUALIFY_GPU.sbatch', screen, ROOT / 'alignment/src/runtime.py',
               ROOT / 'alignment/v98_native_relation_qualification/runtime.py', ROOT / 'dataset_split_v3.json',
               ROOT / 'phase1/vendor/DiT4DiT/DiT4DiT/model/modules/vlm/Cosmos25.py',
               ROOT / 'phase1/vendor/DiT4DiT/DiT4DiT/model/modules/action_model/ActionDiT.py')
    p = dict(utc=now(), clean_LIBERO10_only=True, training_source='Windows(train)',
             start=START, new_updates_per_arm=STEPS, checkpoint_sha256=model['sha256'],
             train_indices=list(range(START, START + STEPS)), validation_indices=indices,
             validation_indices_full=old['validation_indices'], weight=WEIGHT, video_offsets=list(DRAW_OFFSETS),
             arms=list(ARMS), teacher='same current RGB and current policy, detached canonical-draw velocity',
             student='same exact observed latent and all action noise/time; only replace the unobserved video noise tensor',
             common_FM='standard action FM for the alternate draw and original clean video FM in both arms',
             default_inference='unchanged single native video draw, no auxiliary modules',
             tests=self_test(), sources={str(path): sha(path) for path in sources},
             persistent_new_models=0, new_Plus_rollouts=0)
    p['identity_sha256'] = digest(p)
    write(PLAN, p)


def checked():
    p = read(PLAN)
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    assert all(sha(path) == h for path, h in p['sources'].items())
    assert self_test() == p['tests']
    return p


def paired_latents(rt, current, seed, offset):
    from diffusers.utils.torch_utils import randn_tensor

    prepared = rt.prepare_current(current, seed, 1)
    original = prepared['z']
    generator = torch.Generator(device=original.device).manual_seed(seed + offset)
    noise = randn_tensor(original.shape, generator=generator, device=original.device, dtype=original.dtype)
    alternate = torch.where(prepared['mask'].bool(), original, noise)
    return prepared, dict(prepared, z=alternate)


def forward(rt, item, prepared, action_seed, track=False, verify=False):
    model = rt.model.action_model
    # The native runtime explicitly enables gradients in train mode. Use its
    # identical prepare/forward entry points for a detached reference there.
    with torch.set_grad_enabled(track):
        current = item['current']
        sigma = prepared['scheduler'].sigmas[0].to(device='cuda', dtype=rt.e.transformer.dtype).reshape(1)
        _, features = rt.forward_video(prepared, prepared['z'], sigma, rt.required_layers)
        assert features[17].shape == (1, 784, 2048)
        memory = rt.memories(features, current)
        captured, inputs = [], []
        decoder = model.native.action_decoder.register_forward_hook(lambda _module, _args, output: captured.append(output))
        encoder = (model.native.action_encoder.register_forward_pre_hook(
            lambda _module, args: inputs.append(tuple(value.detach() for value in args))) if verify else None)
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(action_seed)
                torch.cuda.manual_seed_all(action_seed)
                fm = rt.action_loss(memory, item)
        finally:
            decoder.remove()
            if encoder is not None:
                encoder.remove()
        assert len(captured) == 1 and model.routing_trace == list(range(8)) and model._memories is None
        horizon = item['actions'].shape[0]
        velocity = captured[0][:, -horizon:]
        assert velocity.requires_grad == track and velocity.shape[1:] == item['actions'].shape
    evidence = {}
    if verify:
        assert len(inputs) == 1 and len(inputs[0]) == 2
        evidence = dict(inputs=inputs[0], mask=prepared['mask'], sigma=sigma,
                        observed=prepared['cond'] * prepared['mask'], future=prepared['z'] * (1 - prepared['mask']))
    return fm, velocity, evidence


def policy_proof(rt, item):
    rt.model.eval()
    cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    original = rt.predict_action(item['current'], 7)
    native, alternate = paired_latents(rt, item['current'], 53, DRAW_OFFSETS[1])
    _, ref, a = forward(rt, item, native, 73, verify=True)
    _, repeat, _ = forward(rt, item, native, 73)
    _, alt, b = forward(rt, item, alternate, 73, verify=True)
    separate = rt.prepare_current(item['current'], 53 + DRAW_OFFSETS[1], 1)
    coupled_current_delta = float(((separate['cond'] - native['cond']) * native['mask']).float().square().mean().sqrt())
    assert coupled_current_delta > 0
    features, meta = rt.action_conditioning_pass(item['current'], 53)
    assert not meta['GT_future_in_condition']
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(73)
        torch.cuda.manual_seed_all(73)
        standard_fm = rt.action_loss(rt.memories(features, item['current']), item)
    fm, _, _ = forward(rt, item, native, 73)
    assert torch.equal(fm, standard_fm)
    assert torch.equal(ref, repeat) and not torch.equal(ref, alt)
    assert all(torch.equal(x, y) for x, y in zip(a['inputs'], b['inputs'], strict=True))
    assert all(torch.equal(a[k], b[k]) for k in ('mask', 'sigma', 'observed'))
    assert not torch.equal(a['future'], b['future'])
    assert torch.equal(cpu_rng, torch.get_rng_state()) and torch.equal(gpu_rng, torch.cuda.get_rng_state())
    assert np.array_equal(original, rt.predict_action(item['current'], 7))
    return dict(same_action_noising_and_time=True, observed_latents_exact=True, alternate_future_noise_distinct=True,
                identical_video_draw_bitwise_exact=True, alternate_velocity_differs=True, unchanged_sampling_and_RNG=True,
                joint_rng_change_observed_latents_RMS=coupled_current_delta, original_training_forward_loss_exact=True)


def update(rt, opt, data, i, weight, probe=False):
    item = data.get(i)
    assert item['split'] == 'train'
    rt.train_mode()
    opt.zero_grad(set_to_none=True)
    seed, action_seed = 100000 + i, 500000 + i
    offset = DRAW_OFFSETS[1 + i % 2]
    native, alternate = paired_latents(rt, item['current'], seed, offset)
    _, ref, _ = forward(rt, item, native, action_seed)
    fm, prediction, _ = forward(rt, item, alternate, action_seed, track=True)
    mask = torch.as_tensor(item['action_mask'], device='cuda', dtype=torch.float32)[None]
    aux = consistency_loss(prediction, ref, mask)
    proof = None
    if probe:
        params = [p for p in rt.e.transformer.parameters() if p.requires_grad]
        gradient = torch.autograd.grad(aux, params, allow_unused=True, retain_graph=True)
        norm = math.sqrt(sum(float(g.float().square().sum()) for g in gradient if g is not None))
        assert norm > 0 and math.isfinite(norm) and not ref.requires_grad
        proof = dict(aux_to_video_LoRA_norm=norm, canonical_target_without_grad=True)
    (fm + weight * aux).backward()
    video_value = None
    if item['future_valid'].all():
        video = rt.video_training_pass(item['current'], item['future_rgb'], 110000 + i)
        video.backward()
        video_value = float(video.detach())
    grad = torch.nn.utils.clip_grad_norm_([par for par in rt.model.parameters() if par.requires_grad], 1.)
    assert torch.isfinite(grad) and torch.isfinite(fm) and torch.isfinite(aux)
    opt.step()
    return dict(index=i, sample=item['key'], episode_index=item['episode_index'], weight=weight,
                action_FM=float(fm.detach()), paired_velocity_MSE=float(aux.detach()), video_FM=video_value, proof=proof)


@torch.no_grad()
def validate(rt, data, indices):
    rt.model.eval()
    rows = []
    for index in indices:
        item = data.get(index)
        assert item['split'] == 'validation'
        video_seed, action_seed = 201000 + index, 601000 + index
        native, alternate = paired_latents(rt, item['current'], video_seed, DRAW_OFFSETS[1 + index % 2])
        fm, original, _ = forward(rt, item, native, action_seed)
        alt_fm, alt, _ = forward(rt, item, alternate, action_seed)
        mask = torch.as_tensor(item['action_mask'], device='cuda', dtype=torch.float32)[None]
        aux = consistency_loss(original, alt, mask)
        physical = rt.predict_action(item['current'], 900 + index)
        norm = normalized_actions(physical, rt.adapter.stats)
        valid = item['action_mask'][:, :6].astype(bool)
        mae = np.abs(norm[:, :6] - item['actions'][:, :6])[valid].mean()
        rows.append(dict(index=index, sample=item['key'], episode_index=item['episode_index'], native_action_FM=float(fm),
                         alternate_action_FM=float(alt_fm), paired_velocity_MSE=float(aux), native_sample_MAE=float(mae)))
    fields = ('native_action_FM', 'alternate_action_FM', 'paired_velocity_MSE', 'native_sample_MAE')
    return dict(metrics={k: mean(r[k] for r in rows) for k in fields}, rows=rows)


def run():
    device = allocation()
    assert_training_allowed()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = checked()
    job = os.environ['SLURM_JOB_ID']
    out = BASE / f'GPU_{job}'
    out.mkdir()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    source, cp = pinned_model('none')
    assert cp['sha256'] == p['checkpoint_sha256']
    rt = Runtime(out / 'runtime', 'none', inference=True)
    opt = optimizer(rt)
    data, val = Windows('train'), Windows('validation')
    first = val.get(p['validation_indices'][0])
    initial, proof, arms = None, None, {}
    for arm in ARMS:
        restored = load(cp['receipt'], rt, source, opt)
        assert restored['step'] == START and restored['coverage']['split'] == 'train' and rt.teacher is None
        del restored
        weight = WEIGHT if arm == 'consistency' else 0.
        start_sha = fingerprint(rt.model)
        if initial is None:
            proof = policy_proof(rt, first)
            initial = validate(rt, val, p['validation_indices'])
            write(out / 'initial.json', dict(proof=proof, initial=initial))
        else:
            assert start_sha == arms['matched_fm']['initial_parameter_sha256']
        updates = []
        for i in p['train_indices']:
            updates.append(update(rt, opt, data, i, weight, probe=i == START and weight > 0))
            if len(updates) % 8 == 0:
                write(out / f'{arm}_progress.json', dict(updates=updates, total_updates=len(updates)))
                print('FUTURE_NOISE_CONSISTENCY_UPDATES', arm, len(updates), flush=True)
        assert fingerprint(rt.model) != start_sha
        end = validate(rt, val, p['validation_indices'])
        before = state(rt, opt)
        physical = rt.predict_action(first['current'], 7)
        raw = io.BytesIO()
        torch.save(payload(rt, opt, START + STEPS, data.coverage_report(), p), raw)
        with torch.no_grad():
            next(q for q in rt.model.parameters() if q.requires_grad).add_(.01)
            next(iter(opt.state.values()))['exp_avg'].add_(.01)
            torch.rand(3, device='cuda')
        raw.seek(0)
        load_raw(raw, rt, p, opt)
        assert same_values(before, state(rt, opt)) and np.array_equal(physical, rt.predict_action(first['current'], 7))
        assert rt.teacher is None
        arms[arm] = dict(initial_parameter_sha256=start_sha, final_parameter_sha256=fingerprint(rt.model), updates=updates,
                         final_validation=end, exact_transient_parameter_optimizer_RNG_and_action_restore=True)
        write(out / f'{arm}_completed.json', arms[arm])
    left, right = [arms[a]['updates'] for a in ARMS]
    assert [x['sample'] for x in left] == [x['sample'] for x in right]
    assert dict(left[0], weight=WEIGHT, proof=right[0]['proof']) == right[0]
    assert arms[ARMS[0]]['final_parameter_sha256'] != arms[ARMS[1]]['final_parameter_sha256']
    final = {a: arms[a]['final_validation']['metrics'] for a in ARMS}
    write(out / 'completed.json', dict(utc=now(), status='completed_actual_matched_clean_smoke', job=job,
          node=device['NodeList'], plan_sha256=p['identity_sha256'], proof=proof, initial_validation=initial,
          arm_results=arms, new_updates_per_arm=STEPS, distinct_training_windows=len({x['sample'] for x in left}),
          distinct_training_episodes=len({x['episode_index'] for x in left}), new_Plus_rollouts=0,
          no_persistent_checkpoint=True, metrics=final))
    print(final, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('--freeze', action='store_true')
    cli.add_argument('--self-test', action='store_true')
    args = cli.parse_args()
    if args.self_test:
        print(self_test())
    elif args.freeze:
        freeze()
    else:
        run()
