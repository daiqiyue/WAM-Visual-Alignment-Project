"""Pinned public data files only; no remote code execution or duplicate model formats."""
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

from v33.common import ROOT, SHARED, now, write
from v34 import safe_storage

BASE = ROOT / 'alignment/v61'
ASSETS = SHARED / 'assets/cosmos_visual_alignment/v61_instruction_teacher'


def digest_file(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def main():
    plan = json.loads((BASE / 'asset_plan.json').read_text())
    assert plan['conditional_including_this_readonly_diagnostic_bytes'] < plan['shared_cap_bytes']
    assert not plan['policy_training_admitted'] and plan['new_GPU_compute'] == 0
    safe_storage.BASE = BASE
    storage = safe_storage.storage_check(plan['shared_reserve_bytes'])
    meta = json.loads((BASE / 'foundation_audit/clip_model_api.json').read_text())
    tree = json.loads((BASE / 'foundation_audit/theia_source_tree.json').read_text())
    assert meta['sha'] == plan['clip_revision'] and tree['sha'] == plan['theia_source_revision']
    wanted = ['config.json', 'tokenizer.json', 'tokenizer_config.json',
              'special_tokens_map.json', 'vocab.json', 'merges.txt', 'model.safetensors']
    files = []
    for name in wanted:
        row = next(r for r in meta['siblings'] if r['rfilename'] == name)
        files.append(dict(name='clip/' + name,
            url=f"https://huggingface.co/{plan['clip_repo']}/resolve/{meta['sha']}/{name}",
            expected_bytes=row['size'], sha256=(row.get('lfs') or {}).get('sha256'),
            git_blob_sha1=None if row.get('lfs') else row['blobId']))
    for kind in ['mean', 'var']:
        name = f'feature_stats/imagenet_{kind}_openai_clip-vit-large-patch14.npy'
        row = next(r for r in tree['tree'] if r['path'] == name)
        files.append(dict(name='theia_stats/' + Path(name).name,
            url=f"https://raw.githubusercontent.com/rai-opensource/theia/{tree['sha']}/{name}",
            expected_bytes=row['size'], sha256=None, git_blob_sha1=row['sha']))
    assert sum(r['expected_bytes'] for r in files) < plan['shared_reserve_bytes']
    records = []
    for row in files:
        destination = ASSETS / row['name']
        destination.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        existed = destination.exists()
        if not existed:
            partial = destination.with_name(destination.name + f'.partial.{os.getpid()}')
            with urllib.request.urlopen(row['url'], timeout=60) as response, partial.open('xb') as stream:
                while chunk := response.read(8 * 1024 * 1024):
                    stream.write(chunk)
            assert partial.stat().st_size == row['expected_bytes'], row['name']
            if row['sha256']:
                assert digest_file(partial) == row['sha256'], row['name']
            else:
                raw = partial.read_bytes()
                blob = b'blob ' + str(len(raw)).encode() + b'\0' + raw
                assert hashlib.sha1(blob).hexdigest() == row['git_blob_sha1'], row['name']
            partial.rename(destination)
        assert destination.stat().st_size == row['expected_bytes'], row['name']
        actual = digest_file(destination)
        if row['sha256']:
            assert actual == row['sha256']
        records.append(dict(**row, local_path=str(destination), actual_sha256=actual,
                            reused=existed, seconds=time.monotonic()-started))
        write(BASE / 'asset_fetch_progress.json', dict(utc=now(), files=records))
        print(row['name'], destination.stat().st_size, 'verified', flush=True)
    write(BASE / 'asset_fetch_completed.json', dict(status='completed', utc=now(),
        files=records, storage_before=storage, storage_after=safe_storage.storage_check(),
        remote_code_executed=False, new_GPU_compute=0, new_training_updates=0, new_rollouts=0))


if __name__ == '__main__':
    main()
