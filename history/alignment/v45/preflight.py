"""Check camera/time lanes, uniform fallback, and no random-number consumption."""
import json
import os
import torch
from v33.common import ROOT, now, write
from .runtime import BASE, plan, weights_from_pixels


def main():
    identity = plan(); torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    before = torch.get_rng_state()
    pixels = torch.zeros(2, 3, 224, 224)
    pixels[1, :, :64] = 1
    weights, details = weights_from_pixels(pixels)
    assert torch.equal(before, torch.get_rng_state())
    assert weights.shape == (1, 784) and not weights.requires_grad
    # Explicit Cosmos index=(time*14+row)*28+view*14+column.
    for time in range(2):
        assert float(weights[0, (time * 14 + 3) * 28 + 7]) > 1
        assert float(weights[0, (time * 14 + 8) * 28 + 7]) == .5
        for row in range(14):
            for col in range(14):
                assert float(weights[0, (time * 14 + row) * 28 + 14 + col]) == 1
    assert torch.equal(weights[:, :392], weights[:, 392:])
    uniform, invalid = weights_from_pixels(pixels, valid=False)
    assert torch.equal(uniform, torch.ones_like(uniform)) and invalid['fallback_uniform']
    static, fallback = weights_from_pixels(torch.zeros_like(pixels))
    assert torch.equal(static, torch.ones_like(static)) and fallback['fallback_uniform']
    reviewed = json.loads((BASE / 'mask_review.json').read_text())
    assert reviewed['status'] == 'admit_qualification_only' and reviewed['all20_external_cases_AI_viewed']
    assert not torch.cuda.is_initialized()
    write(BASE / 'preflight_completed.json', dict(status='completed', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=identity['identity_sha256'], external_and_wrist_lanes_verified=True,
        current_and_future_offsets_verified=True, invalid_future_uniform=True, static_uniform=True,
        no_RNG_consumption=True, no_GPU_compute=True, main_training_not_admitted=True))


if __name__ == '__main__':
    main()
