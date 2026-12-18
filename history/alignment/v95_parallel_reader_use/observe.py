"""Observe the actual native-plus-predictive addition without changing precision."""
from contextlib import contextmanager
import torch


class Observe:
    def __init__(self, expert, mode):
        assert mode in ('native', 'zero_response', 'zero_states')
        self.expert, self.mode = expert, mode
        self.records, self.handles = [], []
        self.native, self.raw, self.delta = {}, {}, {}

    def before(self, index):
        def hook(module, args, kwargs, output):
            assert kwargs['encoder_hidden_states'].shape[1:] == (784, 2048)
            assert output.shape[1] == 9
            self.native[index] = output.detach().clone()
        return hook

    def branch(self, index):
        def hook(module, args, output):
            self.raw[index] = output.detach().clone()
            delta = torch.zeros_like(output) if self.mode == 'zero_response' else output
            self.delta[index] = delta.detach().clone()
            return delta
        return hook

    def after(self, index):
        def hook(module, args, kwargs, output):
            native = self.native.pop(index)
            raw, delta = self.raw.pop(index), self.delta.pop(index)
            rounded_delta = delta.to(native.dtype)
            expected = native + rounded_delta
            assert torch.equal(output, expected), 'Observed hook ordering differs from actual addition'
            n, r, d, y = [v.float() for v in (native, raw, delta, output)]
            fp32_sum = n + rounded_delta.float()
            rms = lambda x: float(x.square().mean().sqrt())
            self.records.append(dict(reader=index, native_dtype=str(native.dtype),
                delta_dtype=str(delta.dtype), native_RMS=rms(n), raw_branch_RMS=rms(r),
                applied_branch_RMS=rms(d), effective_added_RMS=rms(y - n),
                representably_changed_elements=int((output != native).sum()), elements=output.numel(),
                FP32_sum_of_cast_delta_changed_elements=int((fp32_sum != n).sum()),
                native_memory_tokens=784, query_length=9))
        return hook

    def predictor(self, module, args, output):
        assert output.shape[1:] == (32, 512)
        return torch.zeros_like(output) if self.mode == 'zero_states' else output

    @contextmanager
    def installed(self):
        assert not self.handles and self.expert.reader._states is None
        try:
            self.handles.append(self.expert.predictor.register_forward_hook(self.predictor))
            for index, branch in enumerate(self.expert.reader.branches):
                native = self.expert.native.model.transformer_blocks[2 * index].attn1
                # Prepend observes the native response before the frozen parallel hook.
                self.handles.append(native.register_forward_hook(self.before(index), with_kwargs=True, prepend=True))
                self.handles.append(branch.register_forward_hook(self.branch(index)))
                self.handles.append(native.register_forward_hook(self.after(index), with_kwargs=True))
            yield self
        finally:
            for handle in self.handles:
                handle.remove()
            self.handles = []
            assert not self.native and not self.raw and not self.delta
            assert self.expert.reader._states is None
