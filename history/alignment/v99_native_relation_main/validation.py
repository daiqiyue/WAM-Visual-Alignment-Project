"""Same full clean validation and both candidate targets for every arm."""
import torch
from v6.checkpoint import rng,restore_rng
from v34.verify_training import same_values
from v67_arps.teacher import Teacher
from v97_temporal_correspondence.objective import native_fields,relations,bidirectional_KL


@torch.no_grad()
def validate(rt,data,indices):
    saved=rng();rt.model.eval();rows=[]
    teacher=rt.teacher
    if teacher is None:
        if not hasattr(rt,'validation_teacher'):
            before=rng();rt.validation_teacher=Teacher();assert same_values(before,rng())
        teacher=rt.validation_teacher
    cost_before=teacher.cost()
    try:
        for index in indices:
            item=data.get(index);features,mapping=rt.action_conditioning_pass(item['current'],900+index)
            torch.manual_seed(900+index);torch.cuda.manual_seed_all(900+index)
            memories=rt.memories(features,item['current']);action=rt.action_loss(memories,item)
            targets=teacher.targets(item,data);current,future,valid,_=targets
            own=rt.auxiliary(features,targets)
            metrics=None
            if bool(valid[0,0]):
                fields=native_fields(features[17]);student=relations(fields[:,0],fields[:,1])
                repeat_student=relations(fields[:,0],fields[:,0])
                truth=relations(current,future[:,0]);present=relations(current,current)
                metrics={}
                for camera,name in enumerate(['external','wrist']):
                    metrics[name]=dict(future_KL=float(bidirectional_KL(student[:,camera],truth[:,camera])),
                        current_KL=float(bidirectional_KL(student[:,camera],present[:,camera])),
                        repeat_student_future_KL=float(bidirectional_KL(repeat_student[:,camera],truth[:,camera])),
                        repeat_teacher_future_KL=float(bidirectional_KL(present[:,camera],truth[:,camera])))
            rows.append(dict(index=index,sample=item['key'],episode_index=item['episode_index'],task_index=item['task_index'],
                action_FM=float(action),own_auxiliary_KL=float(own),near_valid=bool(valid[0,0]),metrics=metrics))
            assert mapping['GT_future_in_condition'] is False
    finally:restore_rng(saved)
    eligible=[r for r in rows if r['near_valid']]
    aggregate={name:{key:sum(x['metrics'][name][key] for x in eligible)/len(eligible)
        for key in eligible[0]['metrics'][name]} for name in ['external','wrist']} if eligible else None
    return dict(samples=rows,windows=len(rows),episodes=len({r['episode_index'] for r in rows}),near_valid_windows=len(eligible),
        mean_action_loss=sum(x['action_FM'] for x in rows)/len(rows),mean_auxiliary_loss=sum(x['own_auxiliary_KL'] for x in rows)/len(rows),
        common_relation_metrics=aggregate,teacher_cost_before=cost_before,teacher_cost_after=teacher.cost(),
        scope='Independent clean episode validation. Invalid future masked before arithmetic; common target metrics only near-valid windows. KL is not control; repeat teacher has historical privileged inputs.')
