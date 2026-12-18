"""Retry the zero-action v122 setup failure using a lease-compatible name."""

import fcntl
import os
from pathlib import Path
import tempfile

from v33.common import digest, now, sha, write
from v34.evaluation_claim import claim
from v110_key_selected_evaluation.dispatch_ood import observe

from .direct import BASE, EVAL, MANIFEST, OUTPUT, checked, dispatch, read
from .evaluate_gpu import ARM, CLAIM_KEY


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    with tempfile.TemporaryDirectory() as spot:
        with claim(Path(spot),CLAIM_KEY,0) as owner:
            assert owner['arm']==CLAIM_KEY
    with (EVAL/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        report = EVAL/'dispatch.json'
        previous = read(report)
        old = read(MANIFEST)
        assert previous['state']=='terminal_shard_preserved_for_inspection'
        assert observe(previous['CPU_job'])==('COMPLETED','0:0')
        failed, = previous['jobs']
        assert failed['shard']==0 and observe(failed['job'])==('FAILED','1:0')
        assert ARM!=CLAIM_KEY and not (EVAL/'shard0').exists()
        assert not (OUTPUT/'rollouts').exists() and not (EVAL/'budget.json').exists()
        log = BASE/f"eval-gpu-{failed['job']}.log"
        assert "assert re.fullmatch('[a-z_]+', arm)" in log.read_text()
        assert old['identity_sha256']==digest({k:v for k,v in old.items() if k!='identity_sha256'})
        changed = [n for n,value in old['sources'].items() if sha(BASE/n)!=value]
        assert changed==['evaluate_gpu.py']
        archive = EVAL/f"before_claim_fix_GPU_{failed['job']}"
        archive.mkdir()
        for source in (MANIFEST,report):
            (archive/source.name).write_bytes(source.read_bytes())
            assert sha(archive/source.name)==sha(source)
        old['sources']['evaluate_gpu.py'] = sha(BASE/'evaluate_gpu.py')
        failed_proof = dict(GPU_job=failed['job'],zero_policy_actions=True,setup_failure_sha256=sha(log),
                            verified_cpu_lease_key=CLAIM_KEY,previous_manifest_sha256=sha(archive/MANIFEST.name))
        old['lease_compatibility_revision'] = failed_proof
        old['identity_sha256'] = digest({k:v for k,v in old.items() if k!='identity_sha256'})
        previous.update(utc=now(),jobs=[],state='qualified_claim_key_retry',preserved_zero_action=failed_proof)
        write(MANIFEST,old)
        checked()
        write(report,previous)
    dispatch()


if __name__=='__main__':
    main()
