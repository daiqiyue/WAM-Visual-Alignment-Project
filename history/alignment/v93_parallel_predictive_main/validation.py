"""Fixed clean episode validation; targets never enter the action memory."""
import torch
from torch.nn import functional as F

from v6.checkpoint import rng,restore_rng
from v34.verify_training import same_values
from v67_arps.teacher import Teacher


@torch.no_grad()
def validate(runtime,data,indices):
    saved=rng();runtime.model.eval();rows=[]
    teacher=runtime.teacher
    if teacher is None:
        if not hasattr(runtime,'validation_teacher'):
            before=rng();runtime.validation_teacher=Teacher();assert same_values(before,rng())
        teacher=runtime.validation_teacher
    cost_before=teacher.cost()
    try:
        for index in indices:
            item=data.get(index)
            features,_=runtime.action_conditioning_pass(item['current'],900+index)
            torch.manual_seed(900+index);torch.cuda.manual_seed_all(900+index)
            action,states=runtime.action_loss(features,item)
            targets=teacher.targets(item,data)
            own,details=runtime.representation_loss(states,targets)
            current,future,valid,metadata=targets
            with torch.autocast('cuda',dtype=torch.bfloat16):
                predictions=runtime.model.state_heads(states)
                null=runtime.model.state_heads(torch.zeros_like(states))
            metrics={}
            for h,label in enumerate(['near','far']):
                metrics[label]=None
                if not bool(valid[0,h]):continue
                metrics[label]={}
                for c,camera in enumerate(['external','wrist']):
                    pred=predictions['absolute'][:,h,c].float()
                    target=future[:,h,c].float()
                    present=current[:,c].float()
                    delta=target-present
                    predicted_delta=predictions['delta'][:,h,c].float()
                    metrics[label][camera]=dict(
                        absolute_MSE=float((pred-target).square().mean()),
                        absolute_cosine=float(F.cosine_similarity(pred,target,dim=-1).mean()),
                        repeat_true_current_MSE=float(delta.square().mean()),
                        repeat_true_current_cosine=float(F.cosine_similarity(present,target,dim=-1).mean()),
                        delta_head_to_true_delta_MSE=float((predicted_delta-delta).square().mean()),
                        zero_delta_MSE=float(delta.square().mean()),
                        zero_state_absolute_MSE=float((null['absolute'][:,h,c].float()-target).square().mean()))
            rows.append(dict(index=index,sample=item['key'],task_index=item['task_index'],
                action_loss=float(action),representation_loss=float(own),
                common_true_future_metrics=metrics,
                own_objective_details={k:v for k,v in details.items() if k!='target_metadata'}))
    finally:restore_rng(saved)
    return dict(samples=rows,windows=len(rows),episodes=len({r['sample'].split(':')[0] for r in rows}),
        mean_action_loss=sum(r['action_loss'] for r in rows)/len(rows),
        mean_representation_loss=sum(r['representation_loss'] for r in rows)/len(rows),
        teacher_cost_before=cost_before,teacher_cost_after=teacher.cost(),
        scope='Independent clean episodes only; current-control delta head targets current features, none heads untrained. Common future metrics are not identical training objectives or control scores.')
