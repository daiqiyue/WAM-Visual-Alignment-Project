"""Apply an anchored horizontal correction gradually, on the original command clock."""

import numpy as np
from scipy.spatial.transform import Rotation

from research_week_20261204.placement_settle.packet_control import norm_cap


def carry_profiles(donor,shifts,windows,receiver):
    revised = shifts.copy()
    events = []
    for release,event in sorted(windows.items()):
        first = (event['grasp']//8+1)*8
        full = release//8*8
        assert first<full
        ref = donor['pose'][release]
        obj = ref[:3]+shifts[release]+Rotation.from_rotvec(ref[3:6]).apply(event['object_in_hand'])
        delta = np.asarray(receiver)+event['object_to_plate']-obj
        delta[2] = 0.
        delta = norm_cap(delta,.05)
        for k in range(first,min(full+17,len(revised)),8):
            u = (k-first)/(full-first) if k<=full else 1-(k-full)/16.
            revised[k] += (u*u*(3.-2.*u))*delta
        events.append(dict(first=first,first_nonzero=first+8,full=full,opening=release,end=full+16,
                           horizontal_delta=delta.tolist()))
    return revised,events
