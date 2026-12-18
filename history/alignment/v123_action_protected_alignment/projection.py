"""Action-protected alignment directions in a frozen AdamW diagonal metric."""

import math

import torch


def inner(left, right, metric):
    """Weighted dot product over a collection of FP32 trainable tensors."""
    terms = [(a.double()*b.double()*d.double()).sum() for a,b,d in zip(left,right,metric,strict=True)]
    return float(torch.stack(terms).sum())


def protected(action, teacher, metric, maximum_relative_norm):
    aa = inner(action,action,metric)
    dd = inner(teacher,teacher,metric)
    ad = inner(action,teacher,metric)
    assert aa >= 0 and dd >= 0 and maximum_relative_norm > 0
    if aa == 0 or dd == 0:
        return tuple(torch.zeros_like(x) for x in teacher), dict(action_squared=aa,teacher_squared=dd,
            action_teacher_dot=ad,projection=0.,scale=0.,guarded_dot=0.,guarded_squared=0.)
    projection = -min(ad,0.)/aa
    direction = tuple(gv+projection*ga for ga,gv in zip(action,teacher,strict=True))
    squared = inner(direction,direction,metric)
    scale = min(1.,maximum_relative_norm*math.sqrt(aa/squared)) if squared else 1.
    direction = tuple(scale*v for v in direction)
    dot = inner(action,direction,metric)
    result_norm = inner(direction,direction,metric)
    assert dot >= -1e-6*math.sqrt(aa*dd)
    assert result_norm <= (1+1e-6)*maximum_relative_norm**2*aa
    return direction,dict(action_squared=aa,teacher_squared=dd,action_teacher_dot=ad,
        projection=projection,scale=scale,guarded_dot=dot,guarded_squared=result_norm)


def report(action, video, teacher, metric, max_relative):
    direction, terms = protected(action,teacher,metric,max_relative)
    aa,dd,ad = (terms[k] for k in ('action_squared','teacher_squared','action_teacher_dot'))
    terms.update(metric_cosine=ad/math.sqrt(aa*dd) if aa and dd else None,
        teacher_to_action_metric_norm=math.sqrt(dd/aa) if aa else None,
        teacher_action_conflict=bool(ad<0 and aa and dd),
        video_action_dot=inner(video,action,metric),
        alignment_direction_retained_fraction=math.sqrt(terms['guarded_squared']/dd) if dd else None,
        teacher_guarded_dot=inner(teacher,direction,metric))
    return terms
