"""Measure the actual old full-head checkpoint in CPU RAM, without adoption."""
from datetime import datetime, timezone
import gc
import gzip
import io
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from checkpoint_codec_feasibility.benchmark import pack, state
from checkpoint_codec_feasibility.codec import encode, decode
from native_kv_alignment_followup.common import ROOT, sha, write
from native_kv_alignment_followup.state_digest import digest_state

BASE = Path(__file__).resolve().parent


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_available()
    torch.set_num_threads(2)
    plan = json.loads((BASE / 'inputs.json').read_text())
    for path, expected in plan['sources'].items():
        assert sha(path) == expected, path
    source = Path(plan['checkpoint'])
    assert source.stat().st_size == plan['checkpoint_bytes']
    assert sha(source) == plan['checkpoint_sha256']
    qualified = json.loads(Path(plan['previous_codec_CPU_summary']).read_text())
    assert qualified['fixtures']['tiny_nonzero_AdamW_next_update_exact']
    assert qualified['fixtures']['scalar_empty_noncontiguous_BF16_integer_bytes_exact']
    codec = BASE.parent / 'codec.py'
    assert qualified['analysis_sources'][str(codec)] == sha(codec)
    out = BASE / ('CPU_' + os.environ['SLURM_JOB_ID'])
    out.mkdir()
    started = perf_counter()
    original = torch.load(source, map_location='cpu', weights_only=False, mmap=True)
    assert original['step'] == 5000
    parameters = original['parameters']
    action_parameters = sum(v.numel() for k, v in parameters.items() if k.startswith('action_model.'))
    total_parameters = sum(v.numel() for v in parameters.values())
    assert action_parameters == 167287560 and total_parameters == 170728200
    assert all(v.dtype == torch.float32 for v in parameters.values())
    original_full_hash = digest_state(original)
    original_training_hash = digest_state(state(original))
    tick = perf_counter()
    baseline_raw_bytes, baseline = pack(original)
    baseline_seconds = perf_counter() - tick
    baseline_bytes = len(baseline)
    del baseline
    gc.collect()
    tick = perf_counter()
    encoded_raw_bytes, encoded = pack(encode(original))
    encoding_seconds = perf_counter() - tick
    tick = perf_counter()
    with gzip.GzipFile(fileobj=io.BytesIO(encoded), mode='rb') as stream:
        restored = decode(torch.load(io.BytesIO(stream.read()), map_location='cpu', weights_only=False))
    decoding_seconds = perf_counter() - tick
    assert digest_state(restored) == original_full_hash
    assert digest_state(state(restored)) == original_training_hash
    assert sha(source) == plan['checkpoint_sha256']
    result = dict(cpu_job=os.environ['SLURM_JOB_ID'], utc=datetime.now(timezone.utc).isoformat(),
        status='completed_actual_full_action_head_CPU_RAM_codec_measurement',
        actual_checkpoint=str(source), original_bytes=source.stat().st_size,
        original_sha256=plan['checkpoint_sha256'], original_file_sha256_unchanged=True,
        action_and_bridge_parameters=action_parameters, all_trainable_parameters=total_parameters,
        baseline_reserialized_raw_bytes=baseline_raw_bytes,
        baseline_standard_gzip3_bytes=baseline_bytes,
        byteplane_reserialized_raw_bytes=encoded_raw_bytes, byteplane_gzip3_bytes=len(encoded),
        byteplane_ratio_to_standard_gzip3=len(encoded) / baseline_bytes,
        byteplane_ratio_to_old_uncompressed_file=len(encoded) / source.stat().st_size,
        baseline_encoding_seconds=baseline_seconds, byteplane_encoding_seconds=encoding_seconds,
        byteplane_decoding_seconds=decoding_seconds,
        total_CPU_benchmark_seconds=perf_counter() - started,
        full_CPU_loaded_checkpoint_dictionary_values_exact=True,
        all_parameter_optimizer_RNG_values_and_dtypes_exact=True,
        full_training_state_sha256=original_training_hash,
        full_CPU_loaded_checkpoint_content_sha256=original_full_hash,
        original_archive_byte_layout_preserved='Original file stays untouched; the proposed new format is not byte-identical to its archive.',
        new_Shared_asset_bytes=0, old_assets_modified=0, new_GPU_calls=0,
        new_optimizer_updates=0, new_rollouts=0, adopted_in_current_training=False,
        actual_full_model_GPU_cold_restore_and_next_update='not run; required before any future adoption',
        limitations='Actual old5000-step full-head distribution only; other training steps/architectures need measurement. Storage feasibility is not control or convergence evidence.',
        inputs=plan)
    write(out / 'summary.json', result)
    for path in (Path(__file__), BASE / 'CPU.sbatch', BASE / 'inputs.json'):
        (out / path.name).write_bytes(path.read_bytes())
    write(BASE / 'LATEST.json', dict(cpu_job=os.environ['SLURM_JOB_ID'], path=str(out),
                                    summary_sha256=sha(out / 'summary.json')))
    print('FULL_HEAD_CODEC_MEASURED_EXACT_CPU_VALUES', source.stat().st_size,
          baseline_bytes, len(encoded), original_training_hash, flush=True)


if __name__ == '__main__':
    main()
