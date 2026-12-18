"""Common true-time readout metrics, including the repeat-current references."""
import torch
from v6.checkpoint import rng,restore_rng
from v67_arps.teacher import Teacher
from v70_native_alignment.fit_readout import metrics
from .core import labels

@torch.no_grad()
def validate(runtime,data,indices):
    state=rng();runtime.model.eval();rows=[]
    # none never calls this encoder during optimizer updates or policy execution.
    teacher=runtime.teacher
    if teacher is None:
        if not hasattr(runtime,'validation_teacher'):runtime.validation_teacher=Teacher()
        teacher=runtime.validation_teacher
    try:
        for index in indices:
            item=data.get(index);features,_=runtime.action_conditioning_pass(item['current'],900+index)
            torch.manual_seed(900+index);torch.cuda.manual_seed_all(900+index)
            targets=teacher.targets(item,data)
            action,rep,details,memories=runtime.action_and_representation(features,item,targets)
            current,future,valid,_=targets;truth,eligible=labels(current,future,valid,'future')
            common=[]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                for memory in memories:common.append(metrics(runtime.model.anchor_readout(memory),truth,eligible))
            rows.append(dict(sample=item['key'],action_loss=float(action),representation_loss=float(rep),
                common_true_time_teacher_metrics_by_reader=common,**details))
    finally:restore_rng(state)
    summaries=[]
    for reader in range(8):
        value={}
        for time in ['current','near_future']:
            selected=[r['common_true_time_teacher_metrics_by_reader'][reader][time] for r in rows
                if r['common_true_time_teacher_metrics_by_reader'][reader][time] is not None]
            value[time]=None if not selected else {camera:{key:sum(x[camera][key] for x in selected)/len(selected)
                for key in selected[0][camera]} for camera in ['external','wrist']}
        summaries.append(value)
    return dict(samples=rows,windows=len(rows),episodes=len({r['sample'].split(':')[0] for r in rows}),
        mean_action_loss=sum(r['action_loss'] for r in rows)/len(rows),
        mean_representation_loss=sum(r['representation_loss'] for r in rows)/len(rows),
        common_true_time_metrics_by_reader=summaries,
        scope='frozen true current/near VJEPA2, two cameras, all8 actual action readers; future only supervision/statistics')
