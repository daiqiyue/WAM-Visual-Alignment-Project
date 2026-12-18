"""Check the shared video-LoRA gradient path; no optimizer updates or rollouts."""
import json
import os
import torch

from v6.checkpoint import load
from v6.data import Windows
from v6.runtime import Runtime
from v33.common import ROOT, allocation, digest, now, sha, write
from v34 import safe_storage
from v34.gradient_probe import comparison, add_gradients
from v34.probe import parameter_digest

BASE = ROOT / 'alignment/v38'


def main():
    allocation()
    plan = json.loads((BASE / 'gradient_probe_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    safe_storage.BASE = BASE
    safe_storage.storage_check(1_000_000)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    out = BASE / 'gradient_probe'
    out.mkdir(exist_ok=False)
    runtime = Runtime(out, 'agra_theia', 0)
    assert sha(plan['checkpoint']) == plan['checkpoint_sha256']
    payload = load(plan['checkpoint'], runtime)
    assert payload['step'] == 500
    del payload
    before = parameter_digest(runtime)
    video = [(name, p) for name, p in runtime.e.transformer.named_parameters()
             if p.requires_grad and 'lora_' in name]
    projector = list(runtime.model.alignment_projector.parameters())
    registered = {id(p) for p in runtime.model.parameters() if p.requires_grad}
    assert video and all(id(p) in registered for _, p in video)
    parameters = [p for _, p in video] + projector
    count = len(video)
    data, rows = Windows('train'), []
    for index in plan['training_indices']:
        item = data.get(index)
        runtime.train_mode()
        target = runtime.teacher.targets(item, data)
        assert not target.requires_grad and not any(p.requires_grad for p in runtime.teacher.model.parameters())
        features, mapping = runtime.action_conditioning_pass(item['current'], 100000 + index)
        memories = runtime.memories(features, item['current'])
        torch.manual_seed(500000 + index)
        torch.cuda.manual_seed_all(500000 + index)
        action = runtime.action_loss(memories, item)
        alignment = runtime.alignment_loss(features, target, item['future_valid'])
        auxiliary = .1 * alignment
        aligned = list(torch.autograd.grad(auxiliary, parameters, allow_unused=True, retain_graph=True))
        actor = list(torch.autograd.grad(action, parameters, allow_unused=True))
        assert all(value is None for value in actor[count:]), 'Supervision projector entered action inputs'
        loss_values = dict(action=float(action.detach()), alignment_cosine=float(alignment.detach()))
        del action, alignment, auxiliary, features, memories, target
        video_gradient = [None] * len(parameters)
        loss_values['video'] = None
        eligible = bool(item['future_valid'].all())
        if eligible:
            video_loss = runtime.video_training_pass(item['current'], item['future_rgb'], 110000 + index)
            video_gradient = list(torch.autograd.grad(video_loss, parameters, allow_unused=True))
            loss_values['video'] = float(video_loss.detach())
            del video_loss
        main_gradient = add_gradients(actor, video_gradient)
        action_comparison = comparison(actor[:count], aligned[:count])
        main_comparison = comparison(main_gradient[:count], aligned[:count])
        assert action_comparison['action_norm'] > 0 and action_comparison['objective_norm'] > 0
        assert main_comparison['action_norm'] > 0
        assert all(p.grad is None for p in runtime.model.parameters())
        names = [name for (name, _), gradient in zip(video, aligned[:count])
                 if gradient is not None and bool(gradient.count_nonzero())]
        rows.append(dict(index=index, sample=item['key'], task_index=item['task_index'],
            losses=loss_values, weighted_alignment=.1,
            video_LoRA_action_vs_alignment=action_comparison,
            video_LoRA_action_plus_video_vs_alignment=main_comparison,
            alignment_video_nonzero_tensors=len(names), alignment_video_parameter_names=names,
            projector_not_an_action_input=True, video_training_loss_eligible=eligible,
            mapping=mapping, scope='before clipping and AdamW; same actual action feature path'))
        print(json.dumps(dict(index=index, video_gradients=main_comparison)), flush=True)
        del aligned, actor, video_gradient, main_gradient
    assert before == parameter_digest(runtime)
    assert sha(plan['checkpoint']) == plan['checkpoint_sha256']
    write(BASE / 'gradient_probe_result.json', dict(status='completed', utc=now(),
        job=os.environ['SLURM_JOB_ID'], plan_sha256=plan['identity_sha256'],
        rows=rows, observations=len(rows), optimizer_updates=0, new_rollouts=0,
        trainable_parameters_unchanged=True, checkpoint_unchanged=True,
        alignment_updates_actor_consumed_video_path=True,
        interpretation='nonzero parameter gradients prove the shared optimization path; not OOD/control benefit'))


if __name__ == '__main__':
    main()
