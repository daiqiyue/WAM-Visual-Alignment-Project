"""Check that the additional loss changes deployed video parameters, not only P."""
import json
import os
import torch
from .common import BASE, now, plan, location, write


def main():
    identity = plan(); torch.set_num_threads(1)
    assert json.loads((BASE / 'qualification_verified.json').read_text())['status'] == 'completed'
    weights = {arm: torch.load(location(arm, 'smoke16') / 'step_00016_locked.pt',
        map_location='cpu', weights_only=False)['parameters'] for arm in ['zero','delta']}
    assert weights['zero'].keys() == weights['delta'].keys()
    groups = {'video_LoRA':0., 'action_LoRA':0., 'reader':0., 'projector':0.}
    for name, first in weights['zero'].items():
        second = weights['delta'][name]
        group = 'reader' if name.startswith('action_model.bridge.') else 'action_LoRA' if name.startswith('action_model.') else 'projector' if 'projector' in name else 'video_LoRA'
        groups[group] += float((second.float() - first.float()).square().sum())
    groups = {k:v**.5 for k,v in groups.items()}; assert groups['video_LoRA'] > 0
    write(BASE / 'shared_change_verified.json', dict(status='completed', utc=now(), CPU_job=os.environ['SLURM_JOB_ID'],
        plan_sha256=identity['identity_sha256'], zero_vs_delta16_parameter_L2=groups,
        deployed_video_parameters_differ=True, no_control_benefit_claim=True))


if __name__ == '__main__': main()
