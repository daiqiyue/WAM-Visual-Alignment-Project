"""Source/budget/allocation checks before importing CUDA libraries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from v11.launch import gate as training_gate, digest
from v8.continue_budgeted import check_allocation

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gate():
    value = json.loads((BASE / 'readout_retry/protocol.json').read_text())
    assert digest({k: v for k, v in value.items() if k != 'identity_sha256'}) == value['identity_sha256']
    assert value['steps'] == [0, 1000, 2000] and len(value['cases']) == 20
    assert value['GPU_cap_seconds'] == 900
    for name, expected in value['source_sha256'].items(): assert sha(ROOT / name) == expected, name
    for name, expected in value['input_sha256'].items(): assert sha(ROOT / name) == expected, name
    proof = json.loads((BASE / 'readout_retry/evidence/cpu_data_contract.json').read_text())
    assert proof['status'] == 'passed_actual_saved_validation_indices_specs_and_augmentation_metadata'
    assert proof['protocol_sha256'] == value['identity_sha256']
    training = training_gate('full')
    admission = json.loads((BASE / 'evidence/pilot_admission.json').read_text())
    maximum = 4885 + admission['actual_smoke_GPU_seconds'] + 3795 + 1601 + 408 + 900
    assert maximum <= 18000 and maximum == value['combined_maximum_GPU_seconds']
    out = BASE / 'outputs' / training['labels']['full'] / 'teacher_anchored/seed0'
    state = json.loads((out / 'status.json').read_text())
    assert state['status'] == 'completed' and state['updates_completed'] == 2000
    assert state['resume_test']['passed'] and state['inference_test']['exact_repeat']
    assert json.loads((out / 'restore_loss_checks.json').read_text())['same_augmentation_and_all_losses']
    assert all((out / f'validation_{step:05d}.json').is_file() for step in value['steps'])
    assert all((out / f'step_{step:05d}_locked.pt').is_file() for step in value['steps'] if step)
    assert sha(out / 'step_01000_locked.pt') == value['checkpoint1000_sha256']
    value['training_output'] = str(out)
    return value


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(); value = gate(); assert 'torch' not in sys.modules
    check_allocation({'GPU_caps_seconds': {'training': value['GPU_cap_seconds']}}, 'full')
    raw = subprocess.run(['scontrol', 'show', 'job', '-o', os.environ['SLURM_JOB_ID']],
        capture_output=True, text=True, check=True, timeout=20).stdout
    fields = dict(p.split('=', 1) for p in raw.split() if '=' in p)
    assert fields['Account'] == 'ece' and fields['Partition'] == 'coe-gpu' and fields['QOS'] == 'coe-ice'
    assert fields.get('Restarts', '0') == '0'
    if args.check_only:
        print('Passed fixed0/1000/2000 readout source/budget/allocation guard before torch', flush=True); return
    from .run import run
    run(value)


if __name__ == '__main__': main()
