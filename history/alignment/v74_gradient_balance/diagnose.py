"""Zero-update objective-gradient balance on fixed clean calibration windows."""
import gc
import json
import math
import random
import traceback
from pathlib import Path

import numpy as np
import torch
from v33.common import ROOT, SHARED, allocation, digest, now, sha, write
from v34 import safe_storage
from v6.checkpoint import load
from v6.data import Windows
from v6.readout import tensor_digest
from v67_arps.utils import fingerprint
from v72_native_anchor.core import Runtime

BASE = ROOT / 'alignment/v74_gradient_balance'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v74_gradient_balance'


def dot(a, b, indices):
    return sum(float(torch.dot(a[i].float().reshape(-1), b[i].float().reshape(-1)))
        for i in indices if a[i] is not None and b[i] is not None)


def summarize(a, v, r, indices, weight):
    aa, vv, rr = dot(a, a, indices), dot(v, v, indices), dot(r, r, indices)
    av, ar, vr = dot(a, v, indices), dot(a, r, indices), dot(v, r, indices)
    norm = lambda x: math.sqrt(max(0., x))
    cos = lambda xy, xx, yy: xy / math.sqrt(xx * yy) if xx > 0 and yy > 0 else None
    combined = norm(aa + vv + 2 * av)
    return dict(action_norm=norm(aa), video_norm=norm(vv), alignment_unweighted_norm=norm(rr),
        alignment_weighted_norm=weight * norm(rr), action_plus_video_norm=combined,
        weighted_alignment_to_action_plus_video=weight * norm(rr) / combined if combined else None,
        cosine_action_video=cos(av, aa, vv), cosine_action_alignment=cos(ar, aa, rr),
        cosine_video_alignment=cos(vr, vv, rr))


def main():
    job = allocation()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    assert 'H200' in torch.cuda.get_device_name(0)
    p = json.loads((BASE / 'plan.json').read_text())
    assert digest({k: v for k, v in p.items() if k != 'identity_sha256'}) == p['identity_sha256']
    for relative, expected in p['sources'].items():
        assert sha(ROOT / relative) == expected, relative
    for model in p['models'].values():
        assert sha(model['checkpoint']) == model['sha256']
    out = ASSETS / 'attempt0'
    assert not out.exists(), 'Preserve old diagnostics; no automatic retry'
    safe_storage.BASE = BASE
    safe_storage.storage_check(50_000_000)
    out.mkdir(parents=True)
    (out / 'model').mkdir()
    write(BASE / 'status.json', dict(status='running', utc=now(), GPU_job=job['JobId'], new_training_updates=0))
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    runtime = Runtime(out / 'model', 'future')
    assert fingerprint(runtime.model) == p['common_initial_trainables_sha256']
    initial_metadata = dict(runtime.initialization)
    readout_digest = tensor_digest(runtime.model.anchor_readout)
    names, parameters = zip(*[(n, v) for n, v in runtime.model.named_parameters() if v.requires_grad])
    assert len(names) == 336 and all(v.dtype == torch.float32 for v in parameters)
    groups = dict(video_LoRA=[], bridge=[], action_LoRA=[])
    for i, name in enumerate(names):
        if name.startswith('action_model.bridge.'):
            groups['bridge'].append(i)
        elif name.startswith('action_model.native.'):
            groups['action_LoRA'].append(i)
        else:
            assert 'lora_' in name, name
            groups['video_LoRA'].append(i)
    groups['shared_video_bridge'] = groups['video_LoRA'] + groups['bridge']
    groups['all_trainables'] = list(range(len(names)))
    assert all(groups.values())
    data, rows, cases = Windows('train'), [], []
    for label in p['case_order']:
        arm = 'current' if label == 'current1000' else 'future'
        runtime.arm, runtime.mode = arm, 'native_anchor_' + arm
        runtime.initialization = dict(initial_metadata, arm=arm, mode=runtime.mode)
        if label != 'C0future':
            model = p['models'][arm]
            payload = load(model['checkpoint'], runtime)
            assert payload['step'] == 1000 and len(payload['parameters']) == 336
            del payload
        before = fingerprint(runtime.model)
        for index in p['train_indices']:
            runtime.train_mode()
            runtime.model.zero_grad(set_to_none=True)
            item = data.get(index)
            targets = runtime.teacher.targets(item, data)
            features, mapping = runtime.action_conditioning_pass(item['current'], 100000 + index)
            assert not mapping['GT_future_in_condition']
            torch.manual_seed(500000 + index)
            torch.cuda.manual_seed_all(500000 + index)
            action, rep, _, memories = runtime.action_and_representation(features, item, targets)
            a = torch.autograd.grad(action, parameters, retain_graph=True, allow_unused=True)
            r = torch.autograd.grad(rep, parameters, allow_unused=True)
            action_value, rep_value = float(action.detach()), float(rep.detach())
            del features, memories, action, rep, targets
            video_value = None
            v = [None] * len(parameters)
            if bool(item['future_valid'].all()):
                video = runtime.video_training_pass(item['current'], item['future_rgb'], 110000 + index)
                video_value = float(video.detach())
                v = torch.autograd.grad(video, parameters, allow_unused=True)
                del video
            stats = {name: summarize(a, v, r, indices, p['alignment_weight']) for name, indices in groups.items()}
            assert stats['shared_video_bridge']['alignment_unweighted_norm'] > 0
            assert stats['action_LoRA']['alignment_unweighted_norm'] == 0
            row = dict(case=label, arm=arm, train_index=index, sample=item['key'],
                action_loss=action_value, video_loss=video_value, own_alignment_loss=rep_value,
                video_objective_eligible=bool(item['future_valid'].all()), groups=stats)
            rows.append(row)
            write(out / 'progress.json', dict(status='running', rows=rows, new_training_updates=0))
            print(label, index, stats['shared_video_bridge'], flush=True)
            del a, v, r
            gc.collect()
        assert fingerprint(runtime.model) == before
        assert tensor_digest(runtime.model.anchor_readout) == readout_digest
        cases.append(dict(case=label, unchanged_trainable_weights=True, fingerprint=before))
    result = dict(status='completed', utc=now(), GPU_job=job['JobId'], plan_sha256=p['identity_sha256'],
        rows=rows, cases=cases, groups={k: dict(tensors=len(v), parameters=sum(parameters[i].numel() for i in v)) for k, v in groups.items()},
        readout_unchanged=True, no_optimizer_constructed=True, no_optimizer_step=True,
        new_training_updates=0, new_scored_rollouts=0,
        scope='Local raw-gradient balance on four fixed clean training windows, not Adam update influence or OOD causality.')
    write(out / 'GPU_completed.json', result)
    write(BASE / 'GPU_completed.json', dict(result=str(out / 'GPU_completed.json'), sha256=sha(out / 'GPU_completed.json'), status='completed'))
    write(BASE / 'status.json', dict(status='completed', utc=now(), GPU_job=job['JobId'], new_training_updates=0))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        write(BASE / 'GPU_failed.json', dict(status='failed', utc=now(), traceback=traceback.format_exc(), new_training_updates=0))
        raise
