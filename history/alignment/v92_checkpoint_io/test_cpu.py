"""Actual nonzero AdamW checkpoints: RAM-only lossless byte/tensor roundtrip."""
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import time

import torch

from v34.verify_training import same_values
from .checkpoint import compress,decompress,stream_sha

BASE=Path(__file__).resolve().parent


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(4)
    p=json.loads((BASE/'plan.json').read_text())
    rows=[]
    for pinned in p['inputs']:
        path=Path(pinned['path'])
        assert path.stat().st_size==pinned['bytes']
        started=time.perf_counter()
        with path.open('rb') as source:
            compressed=io.BytesIO();compress(source,compressed)
        seconds_compress=time.perf_counter()-started
        compressed_bytes=compressed.getbuffer().nbytes
        compressed.seek(0);started=time.perf_counter();raw=decompress(compressed)
        seconds_decompress=time.perf_counter()-started
        assert stream_sha(raw)==pinned['sha256']
        original=torch.load(path,map_location='cpu',weights_only=False)
        restored=torch.load(raw,map_location='cpu',weights_only=False)
        assert same_values(original,restored)
        assert restored['step']==16 and restored['exact_training_resume_available']
        assert restored['optimizer']['state']
        rows.append(dict(arm=pinned['arm'],original_bytes=pinned['bytes'],compressed_bytes=compressed_bytes,
            compressed_to_original_ratio=compressed_bytes/pinned['bytes'],compress_seconds=seconds_compress,
            decompress_seconds=seconds_decompress,entire_original_file_bytes_sha256_exact=True,
            all_parameters_optimizer_RNG_and_metadata_exact=True,
            tensor_count=len(restored['parameters']),optimizer_parameter_states=len(restored['optimizer']['state']),
            original_source_sha256=pinned['sha256'],persistent_checkpoint_copies_written=0))
        del original,restored,raw,compressed
    result=dict(status='completed_CPU_actual_nonzero_checkpoints_lossless_roundtrip',CPU_job=os.environ.get('SLURM_JOB_ID'),
        rows=rows,GPU_used=False,new_training_updates=0,new_rollouts=0,
        old_checkpoints_rewritten=False,new_persistent_checkpoint_copies=0,
        peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        limits='Compression ratio measured at16 only; later checkpoints can compress differently. No new policy restore/inference is implied.')
    (BASE/'completed.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
