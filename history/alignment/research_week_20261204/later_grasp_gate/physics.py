"""Replay both measured arms to verify what changed on every late switch."""

import os
from pathlib import Path
import sys

from ..camera_geometry_gate.qualify import read, sha, write
from ..clean_appearance_router.official_failure_replay import replay
from ..first_grasp_gate import shadow as earlier
from ..first_grasp_gate.physical_readback import trial
from . import direct


def main():
    import torch
    from expanded_plus.protocol import CONFIG, VENDOR
    from simulator_logging import prepare_simulator_logging

    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['MUJOCO_GL'] == 'disable'
    home = direct.HERE
    summary_path = home/'direct_verified.json'
    plan, broad, summary = direct.checked(), earlier.checked(), read(summary_path)
    assert summary['lock'] == sha(direct.LOCK) and summary['plus_training_inputs'] == 0
    out = home/f"physical_CPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    prepare_simulator_logging(out)
    sys.path.insert(0,str(VENDOR))
    os.environ['LIBERO_CONFIG_PATH'] = str(CONFIG)
    torch.set_num_threads(1)
    from libero.libero.envs.env_wrapper import ControlEnv

    rows = []
    for r in sorted(summary['rows'],key=lambda r:r['case']):
        if not r['new_direct_receipt']:
            continue
        cid = r['case']
        case = broad['records'][cid]['case']
        witness = plan['cases'][cid]
        checked = direct.verified(cid,plan)
        assert checked['path'] == r['new_direct_receipt']
        before_rec, before_path = trial(Path(witness['reference']))
        after_rec, after_path = trial(Path(checked['path']).with_name('verified.json'))
        assert before_rec['first'] == after_rec['first']
        before,after = (replay(case,p,ControlEnv) for p in (before_path,after_path))
        assert before['outcome'] == r['first_grasp'] and after['outcome'] == r['later_grasp']
        assert all(a['goal'] == b['goal'] and a['initially'] == b['initially']
                   for a,b in zip(before['predicates'],after['predicates'],strict=True))
        tick = checked['tick']
        for a,b in zip(before['predicates'],after['predicates'],strict=True):
            one,two = a['first_true_step'],b['first_true_step']
            if (one is not None and one<=tick) or (two is not None and two<=tick):
                assert one == two
        rows.append(dict(case=cid,category=case['category'],tick=tick,first_grasp=before,later_grasp=after,
                         earlier_receipt=sha(Path(before_path['receipt'])),direct_receipt=sha(Path(checked['path']))))
        print('Exact late-switch replay',cid,before['outcome'],after['outcome'],flush=True)
    assert len(rows) == len(plan['cases']) == summary['new_rollouts'] == 4
    write(out/'verified.json',dict(summary=sha(summary_path),lock=sha(direct.LOCK),rows=rows,source=sha(Path(__file__)),
          additional_policy_rollouts=0,plus_training_inputs=0))


if __name__ == '__main__':
    main()
