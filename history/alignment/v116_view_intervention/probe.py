"""Re-run the already trained policy with matched single-view substitutions."""
import json
import os
from pathlib import Path
import traceback

import numpy as np
import torch

from expanded_plus.environment import hash_array
from v33.common import allocation, now, sha, write
from v100_native_relation_evaluation.inference import restore
from wrappers.models import CurrentObservation

from .common import BASE, CONDITIONS, checked


def obs(record):
    p = Path(record['obs'])
    assert sha(p) == record['obs_sha256']
    with np.load(p, allow_pickle=False) as r:
        assert set(r.files) == {'image', 'wrist_image', 'proprio', 'instruction'}
        value = CurrentObservation(r['image'], r['wrist_image'], r['proprio'], str(r['instruction'].item()))
    c = record['canonical']
    assert c['image_sha256'] == hash_array(value.image) and c['wrist_sha256'] == hash_array(value.wrist_image)
    assert c['proprio_sha256'] == hash_array(value.proprio) and c['instruction'] == value.instruction
    return value


def paired_inputs(clean, shifted):
    assert clean.instruction == shifted.instruction and np.array_equal(clean.proprio, shifted.proprio)
    return dict(clean=clean, ood=shifted,
                restore_external=CurrentObservation(clean.image, shifted.wrist_image, clean.proprio, clean.instruction),
                restore_wrist=CurrentObservation(shifted.image, clean.wrist_image, clean.proprio, clean.instruction))


def exact_replay(runtime, item, record, seed):
    y = runtime.predict_action(item, seed)
    assert y.shape == (8, 7) and np.isfinite(y).all()
    assert hash_array(y) == record['first_action_sha256'], ('Intact view action replay mismatch', record['obs'])
    return y


def main():
    alloc = allocation()
    p = checked()
    assert tuple(p['conditions']) == CONDITIONS
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    job = os.environ['SLURM_JOB_ID']
    out = BASE / 'runs' / job
    out.mkdir(parents=True, exist_ok=False)
    status_path = out / 'status.json'
    status = dict(status='running', UTC=now(), GPU_job=job, node=alloc['NodeList'],
                  plan_sha256=p['identity_sha256'], exact_pairs_finished=0, non_exact_pairs=0, training_updates=0,
                  new_rollouts=0, model_weights_changed=False)
    write(status_path, status)
    try:
        model, proof, restored = restore(out / 'runtime', 'none')
        assert restored['sha256'] == p['checkpoint_sha256'] and not proof['online_teacher']
        assert proof['original_native784_retained'] and not model.model.training
        clean_cache = {}
        seed = p['seed']
        with (out/'pairs.jsonl').open('x') as stream, torch.no_grad():
            for row in p['pairs']:
                if not row['exact_physical_pair']:
                    status['non_exact_pairs'] += 1
                    continue
                clean_label = row['clean_case_id']
                records = p['cases']
                if clean_label not in clean_cache:
                    original = obs(records[clean_label])
                    clean_cache[clean_label] = (original, exact_replay(model, original, records[clean_label], seed))
                clean, baseline = clean_cache[clean_label]
                ood_case = records[row['case_id']]
                ood = obs(ood_case)
                inputs = paired_inputs(clean, ood)
                output = {'clean': baseline, 'ood': exact_replay(model, ood, ood_case, seed)}
                for mode in ('restore_external', 'restore_wrist'):
                    output[mode] = model.predict_action(inputs[mode], seed)
                    assert output[mode].shape == (8, 7) and np.isfinite(output[mode]).all()
                identical = dict(external=np.array_equal(clean.image, ood.image),
                                 wrist=np.array_equal(clean.wrist_image, ood.wrist_image))
                for name, counterpart in [('external', 'wrist'), ('wrist', 'external')]:
                    if identical[name]:
                        assert np.array_equal(output['restore_' + name], output['ood'])
                        assert np.array_equal(output['restore_' + counterpart], output['clean'])
                record = dict(row, actions={name: arr.tolist() for name, arr in output.items()},
                              dtypes={name: arr.dtype.str for name, arr in output.items()},
                              identical_camera=identical, source_success=ood_case['policy_success'],
                              clean_source_success=records[clean_label]['policy_success'])
                stream.write(json.dumps(record)+'\n')
                stream.flush()
                status['exact_pairs_finished'] += 1
                write(status_path, status)
                if status['exact_pairs_finished'] % 10 == 0:
                    print('VIEW_PAIRS', status['exact_pairs_finished'], flush=True)
        assert status['exact_pairs_finished'] + status['non_exact_pairs'] == 120
        status.update(status='completed_intact_views_replayed', pairs_sha256=sha(out/'pairs.jsonl'),
                      clean_endpoints_reproduced=len(clean_cache), checkpoint_sha256=p['checkpoint_sha256'])
    except Exception:
        status.update(status='infrastructure_error', error=traceback.format_exc())
        raise
    finally:
        write(status_path, dict(status, finished_UTC=now()))


if __name__ == '__main__':
    main()
