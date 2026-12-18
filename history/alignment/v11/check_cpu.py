"""Test clean-target preservation and source routing; no torch/CUDA import."""
import ast
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
from v8.augmentation import augment_current

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]


@dataclass
class Observation:
    image: np.ndarray
    wrist_image: np.ndarray
    proprio: np.ndarray
    instruction: str


def main():
    import sys
    rng = np.random.default_rng(311)
    obs = Observation(rng.integers(0, 256, (128, 128, 3), dtype=np.uint8),
                      rng.integers(0, 256, (128, 128, 3), dtype=np.uint8),
                      np.arange(8, dtype=np.float32), 'fixed CPU data contract')
    obs.image.flags.writeable = False; obs.wrist_image.flags.writeable = False
    clean = [hashlib.sha256(x.tobytes()).hexdigest() for x in [obs.image, obs.wrist_image]]
    global_state = np.random.get_state()
    for seed in range(40):
        a, meta = augment_current(obs, 1200000 + seed)
        b, repeat = augment_current(obs, 1200000 + seed)
        assert np.array_equal(a.image, b.image) and np.array_equal(a.wrist_image, b.wrist_image) and meta == repeat
        assert a.proprio is obs.proprio and a.instruction == obs.instruction
        assert not np.shares_memory(a.image, obs.image) and not np.shares_memory(a.wrist_image, obs.wrist_image)
        assert clean == [hashlib.sha256(x.tobytes()).hexdigest() for x in [obs.image, obs.wrist_image]]
        assert meta['geometric_transform'] == 'identity' and not meta['uses_future']
    now = np.random.get_state()
    assert global_state[0] == now[0] and np.array_equal(global_state[1], now[1]) and global_state[2:] == now[2:]
    source = (BASE / 'objective.py').read_text(); tree = ast.parse(source)
    update = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'update')
    calls = [n for n in ast.walk(update) if isinstance(n, ast.Call)]
    conditions = [n for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr == 'action_conditioning_pass']
    assert len(conditions) == 2
    assert {ast.unparse(n.args[0]) for n in conditions} == {"item['current']", 'augmented'}
    align = [n for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr == 'alignment_loss']
    assert len(align) == 1 and ast.unparse(align[0].args[0]) == 'features' and ast.unparse(align[0].args[1]) == 'teacher_target'
    teachers = [n for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr == 'targets']
    assert len(teachers) == 1 and [ast.unparse(x) for x in teachers[0].args] == ['item', 'data']
    for path in BASE.glob('*.py'): ast.parse(path.read_text())
    prior = json.loads((ROOT / 'alignment/v10/evidence/cpu_checks.json').read_text())
    assert prior['status'] == 'passed_CPU_actual_loss_and_bridge'
    for name, expected in prior['source_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected
    assert 'torch' not in sys.modules
    proof = dict(status='passed_CPU_clean_target_preservation_and_source_routes',
                 actual_existing_augmentation_seeds=40, readonly_clean_pixels_unchanged=True,
                 original_proprio_instruction_preserved=True, global_numpy_RNG_preserved=True,
                 teacher_call_uses_original_item_and_dataset=True,
                 action_forward_inputs='current observation and local noise only; source inspection',
                 unchanged_H17_loss_bridge_CPU_proof_reused=True,
                 full_pretrained_models_loaded=False, CUDA_initialized=False,
                 actual_GPU_teacher_gradient_restore_sampling='not run',
                 source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [BASE / 'runtime.py', BASE / 'objective.py', BASE / 'driver.py', BASE / 'check_cpu.py', ROOT / 'alignment/v8/augmentation.py']})
    target = BASE / 'evidence/cpu_preflight.json'; target.parent.mkdir(parents=True, exist_ok=True)
    assert not target.exists(); target.write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof, indent=2))


if __name__ == '__main__':
    main()
