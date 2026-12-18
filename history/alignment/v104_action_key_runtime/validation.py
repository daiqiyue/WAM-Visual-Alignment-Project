"""Offline clean validation retaining all eight readers and both cameras."""
import torch
from v6.checkpoint import rng, restore_rng
from v34.verify_training import same_values
from v67_arps.teacher import Teacher
from .objective import key_metrics


@torch.no_grad()
def validate(rt, data, indices):
    saved = rng()
    rt.model.eval()
    rows = []
    teacher = rt.teacher
    if teacher is None:
        if not hasattr(rt, 'validation_teacher'):
            before = rng()
            rt.validation_teacher = Teacher()
            assert same_values(before, rng())
        teacher = rt.validation_teacher
    cost_before = teacher.cost()
    try:
        for index in indices:
            item = data.get(index)
            features, mapping = rt.action_conditioning_pass(item['current'], 900 + index)
            assert not mapping['GT_future_in_condition']
            assert mapping['latent_rgb_groups'] == [[0], [2, 4, 6, 8]]
            torch.manual_seed(900 + index)
            torch.cuda.manual_seed_all(900 + index)
            memories = rt.memories(features, item['current'])
            action = rt.action_loss(memories, item)
            keys = rt._action_key_outputs
            targets = teacher.targets(item, data)
            current, future, valid, _ = targets
            own = rt.auxiliary(features, targets)
            metrics = key_metrics(keys, current, future[:, 0], valid[:, 0])
            rows.append(dict(index=index, sample=item['key'], episode_index=item['episode_index'],
                             task_index=item['task_index'], action_FM=float(action),
                             own_auxiliary_KL=float(own), near_valid=bool(valid[0, 0]), key_metrics=metrics))
            del keys, memories, features, targets, current, future, valid
    finally:
        rt._action_key_outputs = None
        restore_rng(saved)
    eligible = [r for r in rows if r['key_metrics'] is not None]
    aggregate = []
    for reader in range(8):
        for view in ('external', 'wrist'):
            items = [next(m for m in r['key_metrics'] if m['reader'] == reader and m['view'] == view)
                     for r in eligible]
            if items:
                aggregate.append(dict(reader=reader, view=view,
                    **{name: sum(m[name] for m in items) / len(items)
                       for name in ('future_KL', 'current_KL', 'repeat_student_future_KL', 'repeat_teacher_future_KL')}))
    return dict(samples=rows, windows=len(rows), episodes=len({r['episode_index'] for r in rows}),
                near_valid_windows=len(eligible),
                mean_action_loss=sum(r['action_FM'] for r in rows) / len(rows),
                mean_auxiliary_loss=sum(r['own_auxiliary_KL'] for r in rows) / len(rows),
                all_reader_key_metrics=aggregate, teacher_cost_before=cost_before, teacher_cost_after=teacher.cost(),
                scope='Clean offline episode validation; all8readers/bothviews; teacher confined to loss/readout, not online. KL is not control success.')
