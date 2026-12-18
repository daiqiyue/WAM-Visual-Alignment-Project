"""Independent paired experiment identities and shared-storage admission."""
from contextlib import contextmanager
import fcntl
import subprocess
from pathlib import Path
from native_kv_weight_followup.common import read, write, sha, digest, done, snapshot, ROOT, SHARED

BASE = Path(__file__).resolve().parent
ASSETS = SHARED/'assets/cosmos_visual_alignment/policy_reference_alignment'
ARMS = ('reference_control', 'reference_and_KV')
CAP, OWN, OTHER = 400_000_000_000, 1_000_000_000, 512_000_000


def checked(arm):
    assert arm in ARMS
    p = read(BASE/'plans'/f'{arm}.json')
    assert p['identity_sha256'] == digest({k:v for k,v in p.items() if k != 'identity_sha256'})
    for name, expected in p['sources'].items():
        assert not Path(name).is_absolute()
        assert sha(ROOT/name) == expected, name
    assert p['condition'] == arm
    return p


@contextmanager
def storage_room():
    report = read(ROOT/'alignment/native_kv_weight_followup/results_review/LATEST.json')
    done(report['cpu_job'])
    with (ROOT/'alignment/v107_action_key_main/storage.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        actual = int(subprocess.check_output(['du','-sx','-B1','--',str(SHARED)],text=True).split()[0])
        own = int(subprocess.check_output(['du','-sx','-B1','--',str(ASSETS)],text=True).split()[0]) if ASSETS.exists() else 0
        projected = actual + max(0,OWN-own) + OTHER
        assert own <= OWN and projected <= CAP, (actual,own,projected,CAP)
        try:
            yield dict(allocated_bytes=actual,own_bytes=own,own_reservation=OWN,
                       other_reserved_bytes=OTHER,projected_bytes=projected,limit=CAP,
                       completed_previous_report_sha256=sha(ROOT/'alignment/native_kv_weight_followup/results_review/LATEST.json'))
        finally:
            fcntl.flock(lock,fcntl.LOCK_UN)


def save_checked(path, runtime, opt, step, coverage, p):
    from v92_checkpoint_io.checkpoint import save
    with storage_room() as capacity:
        write(BASE/'capacity'/f'{p["condition"]}_{step}.json',capacity)
        receipt = save(path,runtime,opt,step,coverage,p,include_optimizer=True)
        assert receipt['bytes'] <= 100_000_000
    return receipt
