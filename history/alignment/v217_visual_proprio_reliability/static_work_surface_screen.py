"""Use a count-matched same-view control when room and work surfaces do not co-occur."""

from unittest.mock import patch

import numpy as np

from . import static_context_screen as screen


BASE = screen.BASE / "work_surface"
ARMS = ("work_surface_replace", "low_work_surface_coverage_replace")


def work_surface_masks(field, view, seed):
    assert field.shape == (2, 196) and view in screen.VIEWS
    coverage = field[1].astype(np.float64) / 65535
    pools = [np.flatnonzero(coverage >= screen.PURE), np.flatnonzero(coverage <= 1-screen.PURE)]
    count = min(len(pools[0]), len(pools[1]), screen.LIMIT)
    if count < 2:
        return None
    rng = np.random.default_rng(seed)
    selected = []
    for pool in pools:
        patch_ids = rng.choice(pool, count, replace=False)
        mask = np.zeros((2, 14, 2, 14), dtype=bool)
        mask[0, patch_ids // 14, screen.VIEWS.index(view), patch_ids % 14] = True
        selected.append(mask.reshape(784))
    assert not (selected[0] & selected[1]).any()
    return selected


def run():
    stage = screen.BASE
    label_readback = screen.label_readback

    def labels():
        with patch.object(screen, "BASE", stage):
            return label_readback()

    with patch.multiple(screen, BASE=BASE, ARMS=ARMS, matched_masks=work_surface_masks, label_readback=labels):
        screen.run()


if __name__ == "__main__":
    run()
