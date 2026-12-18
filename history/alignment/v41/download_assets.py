"""Pinned public assets, byte/hash verification, no credentials or remote code."""
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

from v33.common import ROOT, SHARED, digest, now, sha, write
from v34 import safe_storage

BASE = ROOT / 'alignment/v41'


def verify(path, spec):
    assert path.stat().st_size == spec['size'], path.name
    if spec.get('lfs_sha256'):
        assert sha(path) == spec['lfs_sha256'], path.name
    else:
        blob = hashlib.sha1(b'blob ' + str(spec['size']).encode() + b'\0' + path.read_bytes()).hexdigest()
        assert blob == spec['git_blob'], path.name


def main():
    plan = json.loads((BASE / 'assets_plan.json').read_text())
    assert plan['identity_sha256'] == digest({k: v for k, v in plan.items() if k != 'identity_sha256'})
    for path, expected in plan['sources'].items():
        assert sha(ROOT / path) == expected, path
    safe_storage.BASE = BASE
    safe_storage.storage_check(25_000_000_000)
    directory = Path(plan['destination'])
    assert directory.is_relative_to(SHARED)
    directory.mkdir(parents=True, exist_ok=True)
    actual = []
    for spec in plan['files']:
        name = spec['file']
        assert Path(name).name == name and name in plan['allowlist']
        target = directory / name
        if target.exists():
            verify(target, spec)
        else:
            safe_storage.storage_check(spec['size'] + 1_000_000_000)
            temporary = target.with_suffix(target.suffix + f'.partial.{os.getpid()}')
            assert not temporary.exists()
            url = f"https://huggingface.co/{plan['repo']}/resolve/{plan['revision']}/{name}"
            for attempt in range(3):
                try:
                    request = urllib.request.Request(url + '?download=true&attempt=' + str(attempt), headers={'User-Agent': 'clean-libero-research/1.0'})
                    with urllib.request.urlopen(request, timeout=90) as response, temporary.open('wb') as stream:
                        while chunk := response.read(8*1024*1024):
                            stream.write(chunk)
                    verify(temporary, spec)
                    temporary.replace(target)
                    break
                except (urllib.error.URLError, TimeoutError):
                    # Print no redirected/signed URL or credential-bearing data.
                    print(json.dumps(dict(file=name, network_attempt=attempt+1, status='retry' if attempt<2 else 'failed')), flush=True)
                    if attempt == 2:
                        raise RuntimeError('Public asset network transfer failed; inspect bounded retry record') from None
                    time.sleep(2)
        item = dict(file=name, local_path=str(target), bytes=target.stat().st_size, sha256=sha(target))
        actual.append(item)
        print(json.dumps(item), flush=True)
    capacity = safe_storage.storage_check(0)
    write(BASE / 'download_completed.json', dict(status='completed', utc=now(), job=os.environ['SLURM_JOB_ID'],
        repo=plan['repo'], revision=plan['revision'], assets_plan_sha256=plan['identity_sha256'],
        files=actual, capacity=capacity, network_credentials_used=False, GPU_used=False))


if __name__ == '__main__':
    main()
