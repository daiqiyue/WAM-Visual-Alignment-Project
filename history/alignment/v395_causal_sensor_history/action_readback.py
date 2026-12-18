"""Check whether the frozen causal filter moves actions toward same-state raw RGB."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
import torch

from v33.common import allocation, now, sha, write
from v390_directional_camera_attention import screen as baseline

from . import probe


BASE = Path(__file__).resolve().parent
SCREEN = BASE / 'verified.json'


def error(value, raw):
    difference = (value[:4, :6] - raw[:4, :6]) ** 2
    return [float(np.sqrt(np.mean(part))) for part in (difference[:, :3], difference[:, 3:])]


@torch.no_grad()
def run():
    settings = probe.checked()
    audit = probe.read(SCREEN)
    assert audit['plan'] == settings['identity_sha256'] and audit['optimizer_updates'] == 0
    cases = {row['case']: row for row in audit['rows']}
    assert set(cases) == set(settings['cases']) and len(cases) == 40
    resource = allocation()
    assert 'H100' in torch.cuda.get_device_name().upper()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    plan, weights = baseline.checked(), baseline.gallery.checked()
    out = BASE / f"action_GPU_{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    rt = baseline.native.restored(out, plan, weights['source_checkpoint'], weights)
    stamp = baseline.FrozenCheckpointFingerprint()
    original = stamp(rt.model)
    assert original == weights['source_checkpoint']['fingerprint']
    rt.model.eval().requires_grad_(False)

    rows = []
    for key, receipt in sorted(cases.items()):
        archived = settings['cases'][key]
        assert sha(archived['actions']) == archived['actions_sha256']
        assert sha(receipt['pixel_receipt']) == receipt['pixel_receipt_sha256']
        commands = np.load(archived['actions'], allow_pickle=False)
        guard = probe.read(archived['case']['canonical_start_reference'])
        values = []
        with np.load(receipt['pixel_receipt'], allow_pickle=False) as array:
            for step in probe.LEADS:
                seed = archived['case']['spec']['policy_seed'] + step // 8
                wrist, state = (array[f'{name}_{step}'] for name in ('wrist', 'proprio'))
                raw, distorted, gated = (array[f'{name}_{step}'] for name in ('raw', 'distorted', 'gated'))

                def predict(image):
                    obs = baseline.CurrentObservation(image, wrist, state, guard['instruction'])
                    return rt.predict_action(obs, seed)

                proposed = predict(distorted)
                executed = commands[step:step + 8].copy()
                executed[:, 6] = executed[:, 6] < 0
                np.testing.assert_array_equal(proposed, executed, err_msg=f'{key}, step {step}, seed {seed}')
                clean = predict(raw)
                altered = proposed if np.array_equal(gated, distorted) else predict(gated)
                values.append(dict(step=step, seed=seed, native_distorted_reproduced=True,
                                   input_changed=not np.array_equal(gated, distorted),
                                   action_changed=not np.array_equal(altered, proposed),
                                   original=error(proposed, clean), corrected=error(altered, clean),
                                   original_gripper_disagreement=int(np.count_nonzero(proposed[:4, 6] != clean[:4, 6])),
                                   corrected_gripper_disagreement=int(np.count_nonzero(altered[:4, 6] != clean[:4, 6]))))
        rows.append(dict(case=key, task=receipt['task'], noise=receipt['noise'], measures=values))
        write(out / 'progress.json', dict(rows=rows))
        print('CAUSAL_SENSOR_ACTIONS', key, len(rows), flush=True)

    assert stamp(rt.model) == original
    family = ('motion', 'gaussian', 'zoom', 'fog', 'glass')
    groups = defaultdict(list)
    for row in rows:
        groups[family[(row['noise'] - 1) // 10]].append(row)
    result = {}
    for label, examples in groups.items():
        raw, gate = [np.stack([np.mean([v[name] for v in r['measures']], axis=0) for r in examples])
                     for name in ('original', 'corrected')]
        result[label] = dict(cases=len(examples), raw_case_equal=raw.mean(axis=0).tolist(),
                             corrected_case_equal=gate.mean(axis=0).tolist(),
                             cases_improved=((gate - raw) < 0).sum(axis=0).tolist())
    write(out / 'completed.json', dict(utc=now(), node=resource['NodeList'], source_sha256=sha(SCREEN),
                                      plan=settings['identity_sha256'], checkpoint=plan['checkpoint'],
                                      names=['translation', 'rotation'], results=result, rows=rows,
                                      new_scored_rollouts=0, optimizer_updates=0))
    print('CAUSAL_SENSOR_ACTIONS_VERIFIED', result, flush=True)


if __name__ == '__main__':
    ArgumentParser(description=__doc__).parse_args()
    run()
