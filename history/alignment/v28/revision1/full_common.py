from .common import HERE, ROOT, gate, read, sha, digest, completed


def full_gate():
    plan = gate()
    full = read(HERE / 'evidence/full_source_plan.json')
    assert digest({k: v for k, v in full.items() if k != 'identity_sha256'}) == full['identity_sha256']
    assert full['replay_plan_sha256'] == plan['identity_sha256']
    for name, expected in full['sources'].items():
        assert sha(ROOT / name) == expected, name
    proof = read(HERE / 'evidence/qualification_admission.json')
    assert proof['passed'] and proof['plan_sha256'] == plan['identity_sha256']
    assert sha(HERE / 'evidence/qualification_admission.json') == full['qualification_admission_sha256']
    completed(proof['CPU_job'])
    return plan, full, proof
