"""Present-only control keeps both decoder families, state count and eligibility."""
from .losses import representation_loss


def present_state_loss(predictions, current_teacher, valid_horizons):
    current = current_teacher.detach()[:, None].expand_as(predictions['absolute'])
    absolute = representation_loss(predictions['absolute'], current, valid_horizons)
    second = representation_loss(predictions['delta'], current, valid_horizons)
    return dict(absolute=absolute, second_current=second, total=absolute + second,
        second_head_target='current representation in this control; not a temporal delta')
