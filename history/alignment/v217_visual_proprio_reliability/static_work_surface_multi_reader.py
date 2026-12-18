"""Test the cumulative sensitivity of the eight original action readers."""

from contextlib import contextmanager
from unittest.mock import patch

from . import static_context_screen as screen
from . import static_work_surface_screen as work


BASE = screen.BASE / "multi_reader"
READERS = tuple(range(8))


@contextmanager
def replace_all_values(agent, mask):
    native = agent.model.action_model.native
    order, counts, per_step, handles = [], [], [], []

    def edit(values, reader):
        order.append(reader)
        out = screen.values_to_mean(values, mask)
        counts.append(int((out != values).sum()))
        if reader == READERS[-1]:
            per_step.append(sum(counts[-len(READERS):]))
        return out

    try:
        for reader in READERS:
            attention = native.model.transformer_blocks[2 * reader].attn1
            assert attention.processor.__class__.__name__ == "AttnProcessor2_0" and not attention.norm_cross
            handles.append(attention.to_v.register_forward_hook(
                lambda _m, _arguments, output, i=reader: edit(output, i)))
        yield per_step
        assert order == list(READERS) * 4 and len(per_step) == 4
    finally:
        for handle in handles:
            handle.remove()


def run():
    with patch.object(work, "BASE", BASE), patch.object(screen, "replace_values", replace_all_values):
        work.run()


if __name__ == "__main__":
    run()
