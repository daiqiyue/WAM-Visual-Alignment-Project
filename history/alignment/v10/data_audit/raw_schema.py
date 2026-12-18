"""Bounded anonymous HTTP-range reads of one official raw LIBERO10 schema.

No simulator, CUDA, training, image arrays or policy evaluation is invoked.
The HDF5's dataset values are not read; only names, shapes and attribute keys.
"""
import io
import json
import os
from pathlib import Path
import re
import sys
import urllib.request
import urllib.error
import hashlib
import datetime

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
REPO = 'yifengzhu-hf/LIBERO-datasets'
LIMIT = 16 * 1024 ** 2


def api(url):
    with urllib.request.urlopen(url, timeout=25) as reply:
        body = reply.read(2 * 1024 ** 2 + 1)
    assert len(body) <= 2 * 1024 ** 2
    return json.loads(body)


class Ranges(io.RawIOBase):
    def __init__(self, url, size):
        super().__init__(); self.url = url; self.size = size; self.pos = 0
        self.blocks = {}; self.transferred = 0; self.requests = 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        assert 0 <= self.pos <= self.size
        return self.pos

    def read(self, size=-1):
        if size < 0: size = self.size - self.pos
        assert size <= LIMIT, 'Refuse a whole-file read'
        size = min(size, self.size - self.pos); pieces = []
        while size:
            start = self.pos // 65536 * 65536
            end = min(start + 65536, self.size) - 1
            if start not in self.blocks:
                assert self.transferred + end - start + 1 <= LIMIT, 'Metadata byte cap reached'
                req = urllib.request.Request(self.url, headers={'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'})
                with urllib.request.urlopen(req, timeout=25) as reply:
                    assert reply.status == 206, 'Server ignored byte range; do not read the body'
                    assert reply.headers['Content-Range'] == f'bytes {start}-{end}/{self.size}'
                    block = reply.read(end - start + 2)
                assert len(block) == end - start + 1
                self.blocks[start] = block; self.transferred += len(block); self.requests += 1
            block = self.blocks[start]; offset = self.pos - start
            count = min(size, len(block) - offset); assert count > 0
            pieces.append(block[offset:offset + count]); self.pos += count; size -= count
        return b''.join(pieces)

    def readinto(self, target):
        data = self.read(len(target)); target[:len(data)] = data; return len(data)


def main():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    assert 'torch' not in sys.modules
    config = json.loads((ROOT / 'alignment/v6/storage.json').read_text())
    assets = Path(config['assets_root']) / 'data_provenance/v10_official_raw_LIBERO10'
    assets.mkdir(parents=True, exist_ok=True)
    local = BASE / 'assets'
    if local.is_symlink(): assert local.resolve() == assets
    else:
        assert not local.exists(); local.symlink_to(assets, target_is_directory=True)
    result = dict(status='metadata_probe_started', repo=REPO,
                  checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  byte_cap=LIMIT, HDF5_array_values_read=False,
                  new_training_updates=0, new_rollouts=0, simulator_initialized=False)
    remote = None
    try:
        info = api('https://huggingface.co/api/datasets/' + REPO)
        revision = info['sha']; assert re.fullmatch('[a-f0-9]{40}', revision)
        files = api(f'https://huggingface.co/api/datasets/{REPO}/tree/{revision}/libero_10')
        files = sorted([f for f in files if f['type'] == 'file' and f['path'].endswith('.hdf5')], key=lambda f: f['path'])
        assert len(files) == 10
        (assets / 'official_libero10_tree.json').write_text(json.dumps(dict(revision=revision, files=files), indent=2) + '\n')
        selected = files[0]
        result.update(revision=revision, declared_files=len(files), declared_bytes=sum(f['size'] for f in files),
                      selection='lexicographically first raw LIBERO10 file, independent of any rollout outcome',
                      selected_path=selected['path'], selected_bytes=selected['size'])
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{revision}/{selected["path"]}'
        remote = Ranges(url, selected['size'])
        import h5py
        with h5py.File(remote, 'r') as store:
            data = store['data']; demo_name = sorted(data.keys())[0]; demo = data[demo_name]
            result.update(root_keys=list(store.keys()), data_attribute_keys=list(data.attrs.keys()),
                          selected_demo=demo_name, demo_count=len(data), demo_attribute_keys=list(demo.attrs.keys()),
                          demo_keys=list(demo.keys()))
            schema = {}
            def describe(name, value):
                if isinstance(value, h5py.Dataset):
                    schema[name] = dict(shape=list(value.shape), dtype=str(value.dtype), chunks=value.chunks)
            demo.visititems(describe)
            result['selected_demo_schema'] = schema
            result['has_states_dataset'] = 'states' in schema
            result['has_model_xml_attribute'] = 'model_file' in demo.attrs or 'model_file' in data.attrs
        result['status'] = 'completed_one_raw_file_HDF5_metadata_probe'
    except Exception as exc:
        # Never serialize redirected signed URLs or request headers.
        result.update(status='failed_metadata_probe', error_type=type(exc).__name__,
                      HTTP_status=exc.code if isinstance(exc, urllib.error.HTTPError) else None)
    finally:
        result.update(HDF5_metadata_bytes_transferred=remote.transferred if remote else 0,
                      HTTP_range_requests=remote.requests if remote else 0,
                      torch_imported='torch' in sys.modules,
                      scope='one deterministic file/demo schema; no episode/frame alignment or clean rerender verified',
                      source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        path = BASE / 'raw_schema_result.json'
        assert not path.exists(), 'Preserve the prior probe and error; choose a new attempt for changes'
        path.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
