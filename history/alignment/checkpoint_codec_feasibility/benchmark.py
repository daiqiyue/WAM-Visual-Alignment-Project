"""CPU/RAM-only feasibility check on an existing real8M checkpoint.

Does not adopt this codec in any current training job, write new model assets,
or infer the size of an untrained full151M action-head checkpoint.
"""

from datetime import datetime, timezone
import gzip
import hashlib
import io
import os
from pathlib import Path
from time import perf_counter

import torch

from native_kv_alignment_followup.common import ROOT, done, read, sha, write
from native_kv_alignment_followup.state_digest import digest_state
from .codec import encode, decode

BASE = Path(__file__).resolve().parent


def pack(value):
    raw = io.BytesIO()
    torch.save(value,raw)
    compressed = io.BytesIO()
    with gzip.GzipFile(filename='',mode='wb',fileobj=compressed,mtime=0,compresslevel=3) as stream:
        stream.write(raw.getbuffer())
    return raw.getbuffer().nbytes,compressed.getvalue()


def state(value):
    return dict(parameters=value['parameters'],optimizer=value['optimizer'],rng=value['rng'])


def fixtures():
    torch.manual_seed(7501)
    # Include scalar, empty, noncontiguous, BF16 and integer state tensors.
    samples = dict(scalar=torch.tensor(9.),empty=torch.empty(0),
        matrix=torch.randn(8,9).T,bfloat=torch.randn(11).bfloat16(),
        integers=torch.arange(16,dtype=torch.int64),bools=torch.tensor([True,False]))
    assert digest_state(decode(encode(samples))) == digest_state(samples)
    model = torch.nn.Linear(3,2)
    opt = torch.optim.AdamW(model.parameters(),lr=1e-3)
    pixels = torch.randn(4,3)
    def update():
        opt.zero_grad(set_to_none=True)
        loss = model(pixels).square().mean()
        loss.backward()
        opt.step()
        return float(loss)
    for _ in range(3):
        update()
    original = dict(parameters={k:v.detach().clone() for k,v in model.state_dict().items()},
                    optimizer=opt.state_dict(),rng=torch.get_rng_state().clone())
    _,compressed = pack(encode(original))
    with gzip.GzipFile(fileobj=io.BytesIO(compressed),mode='rb') as stream:
        restored = decode(torch.load(io.BytesIO(stream.read()),map_location='cpu',weights_only=False))
    assert digest_state(original) == digest_state(restored)
    expected_loss = update()
    expected = digest_state(dict(parameters=model.state_dict(),optimizer=opt.state_dict()))
    model.load_state_dict(restored['parameters'])
    opt.load_state_dict(restored['optimizer'])
    torch.set_rng_state(restored['rng'])
    assert update() == expected_loss
    assert digest_state(dict(parameters=model.state_dict(),optimizer=opt.state_dict())) == expected
    return dict(scalar_empty_noncontiguous_BF16_integer_bytes_exact=True,
                tiny_nonzero_AdamW_next_update_exact=True,actual_Cosmos_GPU_calls=0)


def main():
    assert os.environ['SLURM_JOB_ID'].isdecimal() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    out = BASE/('CPU_'+os.environ['SLURM_JOB_ID'])
    out.mkdir(parents=True)
    proof = fixtures()
    previous = ROOT/'alignment/native_kv_alignment_followup'
    audited = read(previous/'training_verified.json')
    done(audited['audit_job'])
    assert audited['completed'] and audited['result']['step'] == 15000
    receipt = audited['result']['checkpoint']
    before = sha(receipt['path'])
    assert before == receipt['sha256']
    started = perf_counter()
    with gzip.open(receipt['path'],'rb') as stream:
        raw = stream.read()
    assert len(raw) == receipt['uncompressed_bytes']
    assert hashlib.sha256(raw).hexdigest() == receipt['uncompressed_sha256']
    original = torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
    expected = digest_state(state(original))
    final = read(audited['result']['segments'][-1]['path'])
    assert expected == final['full_training_state_sha256']
    original_state_sha = digest_state(original)
    baseline_raw,baseline = pack(original)
    tick = perf_counter()
    encoded_raw,encoded = pack(encode(original))
    encoding_seconds = perf_counter()-tick
    tick = perf_counter()
    with gzip.GzipFile(fileobj=io.BytesIO(encoded),mode='rb') as stream:
        restored = decode(torch.load(io.BytesIO(stream.read()),map_location='cpu',weights_only=False))
    decoding_seconds = perf_counter()-tick
    assert digest_state(original) == original_state_sha == digest_state(restored)
    assert digest_state(state(restored)) == expected
    after = sha(receipt['path'])
    assert after == before
    record = dict(cpu_job=os.environ['SLURM_JOB_ID'],utc=datetime.now(timezone.utc).isoformat(),
            status='completed_CPU_RAM_only_benchmark',source_checkpoint=receipt,
            original_source_sha256_unchanged=True,actual_trainable_parameters=sum(x.numel() for x in original['parameters'].values()),
            original_gzip_bytes=receipt['bytes'],reserialized_raw_bytes=baseline_raw,
            reserialized_standard_gzip3_bytes=len(baseline),byteplane_raw_bytes=encoded_raw,
            byteplane_gzip3_bytes=len(encoded),ratio_to_reserialized_standard=len(encoded)/len(baseline),
            encoding_seconds=encoding_seconds,decoding_seconds=decoding_seconds,
            total_CPU_benchmark_seconds=perf_counter()-started,
            all_parameters_optimizer_rng_exact=True,all_checkpoint_metadata_exact=True,
            full_training_state_sha256=expected,full_checkpoint_content_state_sha256=original_state_sha,
            fixtures=proof,new_shared_asset_bytes=0,old_assets_modified=0,new_GPU_calls=0,
            adopted_in_current_training_or_evaluation=False,
            full151M_action_head_storage='unavailable; this real8M checkpoint has a different tensor distribution',
            requirement_before_future_adoption='Actual full-model GPU cold restore and next-update tests remain required.',
            analysis_sources={str(p):sha(p) for p in (Path(__file__),BASE/'codec.py',BASE/'CPU.sbatch')})
    for path in (Path(__file__),BASE/'codec.py',BASE/'CPU.sbatch'):
        (out/path.name).write_bytes(path.read_bytes())
    write(out/'summary.json',record)
    write(BASE/'LATEST.json',dict(cpu_job=os.environ['SLURM_JOB_ID'],path=str(out),summary_sha256=sha(out/'summary.json')))
    print('REAL_CHECKPOINT_BYTEPLANES_EXACT',len(baseline),len(encoded),expected,flush=True)


if __name__=='__main__':
    main()
