"""Identity and current-only inputs for the fixed20 native sampling diagnosis."""
from pathlib import Path
import json
import hashlib
from v24.common import ROOT, gate as training_gate, digest, sha, read

HERE = Path(__file__).resolve().parent
DOMAINS = ['clean', 'photometric', 'background', 'official_optical']
SETTINGS = ['background_aug', 'uniform_memory', 'velocity_memory']


def write_new(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2)


def gate(require_inputs=False):
    training, _ = training_gate()
    plan = read(HERE / 'evidence/plan.json')
    assert digest({k:v for k,v in plan.items() if k != 'identity_sha256'}) == plan['identity_sha256']
    assert plan['training_plan_sha256'] == training['identity_sha256']
    assert all(sha(p) == h for p,h in plan['sources'].items())
    for model in plan['models']:
        assert sha(model['checkpoint']) == model['sha256']
    if require_inputs:
        proof = read(HERE / 'evidence/CPU_preflight.json')
        assert proof['passed'] and proof['plan_sha256'] == plan['identity_sha256']
        assert all(sha(p) == h for p,h in proof['inputs'].items())
        from v21.training_common import completed
        completed(proof['CPU_job'])
    return plan


def array_sha(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def returned_robot(raw, stats):
    """Exact existing Runtime.predict_action postprocessing; policy is not replaced."""
    import numpy as np
    normalized = np.clip(raw[:, :7].astype(np.float32), -1, 1)
    normalized[:, 6] = np.where(normalized[:, 6] < .5, 0, 1)
    lo, hi = np.array(stats['min']), np.array(stats['max'])
    mask = stats.get('mask', np.ones_like(lo, dtype=bool))
    return np.where(mask, .5 * (normalized + 1) * (hi-lo) + lo, normalized)


def demo_robot(target, stats):
    """Decode already verified labels without clipping the demonstration target."""
    import numpy as np
    lo, hi = np.array(stats['min']), np.array(stats['max'])
    return np.where(stats.get('mask', np.ones_like(lo, dtype=bool)),
                    .5 * (target[:, :7] + 1) * (hi-lo) + lo, target[:, :7])


def executed(command):
    import numpy as np
    value = np.array(command, copy=True)
    value[:, 6] = np.where(value[:, 6] < .5, 1, -1)
    return value
