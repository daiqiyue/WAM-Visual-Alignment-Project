"""Real wholeC0, native actor K/V, actual gradients; no optimizer or rollout."""
import json
import os
import random
import traceback
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from v33.common import ROOT, SHARED, allocation, now, digest, sha, write
from v6.data import Windows
from v6.checkpoint import rng
from v34.verify_training import same_values
from v67_arps.utils import fingerprint
from v98_native_relation_qualification.runtime import Runtime
from v97_temporal_correspondence.objective import native_fields, relations, bidirectional_KL
from .capture import observe, replay, projections

BASE = Path(__file__).parent
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v103_action_key_relation'


def norm(values):
    return sum(float(x.float().square().sum()) for x in values if x is not None) ** .5


def main():
    resources = allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    p = json.loads((BASE / 'plan.json').read_text())
    assert p['identity_sha256'] == digest({k: v for k, v in p.items() if k != 'identity_sha256'})
    for name, expected in p['sources'].items():
        assert sha(ROOT / name) == expected, name
    out = ASSETS / ('GPU_' + os.environ['SLURM_JOB_ID'])
    assert not out.exists()
    out.mkdir(parents=True)
    random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    write(BASE / 'GPU_status.json', dict(status='running', phase='wholeC0_loading', GPU_job=os.environ['SLURM_JOB_ID'], optimizer_updates=0))
    rt = Runtime(out / 'runtime', 'future', seed=0, inference=False)
    initial = fingerprint(rt.model)
    qualification = json.loads((ROOT / 'alignment/v98_native_relation_qualification/completed.json').read_text())
    assert initial == qualification['results'][0]['common_initial_trainables_sha256']
    head = rt.model.action_model
    frozen_keys = projections(head)
    assert all(not any(q.requires_grad for q in module.parameters()) for (i, kind), module in frozen_keys.items() if kind == 'k')
    video_params = [q for q in rt.e.transformer.parameters() if q.requires_grad]
    bridge_params = [q for q in head.bridge.parameters() if q.requires_grad]
    action_params = [q for q in head.native.parameters() if q.requires_grad]
    rows, gradients, parities = [], [], []
    for split in ['train', 'validation']:
        data = Windows(split)
        for sample in p['samples'][split]:
            index = sample['index']; item = data.get(index)
            assert data.spec(index) == sample['spec']
            qualified = split == 'train' and index in p['gradient_train_indices']
            if qualified:
                rt.model.eval()
                before = rt.predict_action(item['current'], 103000 + index)
                with observe(head) as prediction_records:
                    observed = rt.predict_action(item['current'], 103000 + index)
                assert np.array_equal(before, observed)
                assert all(len(v) == 4 for v in prediction_records.values())
                del prediction_records, observed
            before_rng = rng()
            current, future, valid, metadata = rt.teacher.targets(item, data)
            assert same_values(before_rng, rng()) and bool(valid[0, 0])
            if split == 'train': rt.train_mode()
            else: rt.model.eval()
            with torch.set_grad_enabled(split == 'train'):
                features, mapping = rt.action_conditioning_pass(item['current'], 900 + index)
                assert not mapping['GT_future_in_condition'] and mapping['latent_rgb_groups'] == [[0], [2, 4, 6, 8]]
                memories = rt.memories(features, item['current'])
                assert all(torch.equal(m, features[17]) for m in memories)
                torch.manual_seed(500000 + index); torch.cuda.manual_seed_all(500000 + index)
                with observe(head) as observations:
                    action = rt.action_loss(memories, item)
                assert bool(torch.isfinite(action))
                assert head.routing_trace == list(range(8))
                projected = replay(head, observations)
                target = relations(current, future[:, 0]).detach()
                teacher_repeat = relations(current, current).detach()
                raw = native_fields(features[17])
                raw_relation = relations(raw[:, 0], raw[:, 1])
                saved = dict(teacher=target.cpu().numpy(), teacher_repeat=teacher_repeat.cpu().numpy(),
                             raw=raw_relation.detach().cpu().numpy())
                metrics, key_losses = [], []
                for kind in ['k', 'v']:
                    values, repeated = [], []
                    for layer in range(8):
                        field = native_fields(projected[layer, kind])
                        predicted = relations(field[:, 0], field[:, 1])
                        repeat = relations(field[:, 0], field[:, 0])
                        loss = bidirectional_KL(predicted, target)
                        assert torch.isfinite(loss)
                        if kind == 'k': key_losses.append(loss)
                        for camera, name in enumerate(['external', 'wrist']):
                            metrics.append(dict(kind=kind, reader=layer, view=name,
                                future_KL=float(bidirectional_KL(predicted[:, camera], target[:, camera]).detach()),
                                repeat_current_KL=float(bidirectional_KL(repeat[:, camera], target[:, camera]).detach())))
                        values.append(predicted.detach().cpu().numpy()); repeated.append(repeat.detach().cpu().numpy())
                    saved[kind] = np.stack(values); saved[kind + '_repeat'] = np.stack(repeated)
                key_loss = torch.stack(key_losses).mean()
                if split == 'train':
                    a = torch.autograd.grad(action, [features[17]], retain_graph=True)[0]
                    k = torch.autograd.grad(key_loss, [features[17]], retain_graph=True)[0]
                    bridges = torch.autograd.grad(key_loss, bridge_params, retain_graph=True, allow_unused=True)
                    qv = torch.autograd.grad(key_loss, action_params, retain_graph=True, allow_unused=True)
                    assert all(g is None for g in qv), 'Fixed keys auxiliary unexpectedly used trainable actionQ/V parameters'
                    assert bool(torch.isfinite(k).all()) and norm(bridges) > 0
                    grad = dict(index=index, sample=item['key'], action_FM=float(action.detach()), key_KL=float(key_loss.detach()),
                                action_to_H17=norm([a]), key_to_H17=norm([k]), key_to_bridges=norm(bridges),
                                key_to_current_H17=norm([k.reshape(1, 2, 14, 28, -1)[:, 0]]),
                                key_to_future_H17=norm([k.reshape(1, 2, 14, 28, -1)[:, 1]]),
                                action_key_gradient_cosine=float(F.cosine_similarity(a.float().flatten(), k.float().flatten(), dim=0)),
                                direct_auxiliary_to_action_QV_LoRA=False)
                    assert grad['action_to_H17'] > 0 and grad['key_to_current_H17'] > 0 and grad['key_to_future_H17'] > 0
                    if qualified:
                        vs = torch.autograd.grad(key_loss, video_params, retain_graph=True, allow_unused=True)
                        assert all(torch.isfinite(x).all() for x in vs if x is not None)
                        grad['key_to_video_LoRA'] = norm(vs)
                        assert grad['key_to_video_LoRA'] > 0
                        del vs
                    gradients.append(grad)
                    del a, k, bridges, qv
                path = out / (split + f'_{index:04d}_relations.npz')
                np.savez_compressed(path, **saved)
                rows.append(dict(split=split, index=index, sample=item['key'], task_index=item['task_index'],
                    episode_index=item['episode_index'], relation_file=str(path), relation_sha256=sha(path),
                    key_KL=float(key_loss.detach()), raw_H17_KL=float(bidirectional_KL(raw_relation, target).detach()),
                    metrics=metrics, mapping=mapping, teacher_metadata=metadata,
                    actual_projection_replay_exact=True, replay_RNG_unchanged=True,
                    actual_FM_KV_calls=16, projected_width=projected[0, 'k'].shape[-1]))
                del features, memories, action, observations, projected, target, teacher_repeat, raw, raw_relation
                del field, predicted, repeat, loss, key_losses, key_loss, current, future, valid
            if qualified:
                rt.model.eval(); after = rt.predict_action(item['current'], 103000 + index)
                assert np.array_equal(before, after)
                parities.append(dict(index=index, observer_actions_exact=True, after_loss_actions_exact=True, actual_sampler_KV_calls=64))
                del before, after
            write(BASE / 'GPU_status.json', dict(status='running', phase='actual_KV_measurements', GPU_job=os.environ['SLURM_JOB_ID'],
                  completed_windows=len(rows), optimizer_updates=0))
            print('MEASURED_ACTUAL_KV', split, index, rows[-1]['key_KL'], flush=True)
    assert fingerprint(rt.model) == initial
    assert sum(path.stat().st_size for path in out.rglob('*') if path.is_file()) < p['maximum_new_shared_bytes']
    result = dict(status='completed_real_actor_key_relation_GPU_pending_CPU', utc=now(), GPU_job=os.environ['SLURM_JOB_ID'],
                  plan_sha256=p['identity_sha256'], resources=resources, samples=rows, gradients=gradients, sampler_parity=parities,
                  initial_common_trainables_sha256=initial, trainables_unchanged=True, frozen_keys_verified=True,
                  teacher_cost=rt.teacher.cost(), optimizer_updates=0, new_rollouts=0, training_admitted=False)
    write(out / 'completed.json', result)
    write(BASE / 'GPU_completed.json', dict(status=result['status'], result=str(out / 'completed.json'), sha256=sha(out / 'completed.json')))
    print('ACTUAL_KEY_FEASIBILITY_COMPLETE_NO_UPDATES', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        write(BASE / ('failed_' + os.environ.get('SLURM_JOB_ID', 'unknown') + '.json'),
              dict(status='failed', traceback=traceback.format_exc(), optimizer_updates=0, new_rollouts=0))
        raise
