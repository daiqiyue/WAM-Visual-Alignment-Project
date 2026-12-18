"""Read bounded byte ranges of public HDF5 data without caching image payloads on disk."""

from collections import OrderedDict
from io import RawIOBase, SEEK_CUR, SEEK_END, SEEK_SET
import re

import requests


class RangeFile(RawIOBase):
    def __init__(self, url, byte_limit=32 * 1024**2):
        super().__init__()
        self.url = url
        self.limit = byte_limit
        self.downloaded = 0
        self.blocks = OrderedDict()
        self.size = None
        self.position = 0
        self.block_size = 256 * 1024
        self.session = requests.Session()
        self.block(0)

    def block(self, index):
        if index in self.blocks:
            self.blocks.move_to_end(index)
            return self.blocks[index]
        start = index * self.block_size
        end = start + self.block_size - 1
        if self.size is not None:
            end = min(end, self.size - 1)
        if self.downloaded + end - start + 1 > self.limit:
            raise OSError(f'Public byte-range budget exceeded after {self.downloaded} bytes')
        headers = {'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'}
        with self.session.get(self.url, headers=headers, params={'read_block': str(index)}, stream=True, timeout=(8, 12)) as reply:
            extent = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', reply.headers.get('Content-Range', ''))
            if reply.status_code != 206 or extent is None:
                raise OSError(f'Required HTTP 206 range response, received {reply.status_code}')
            lo, hi, size = map(int, extent.groups())
            if lo != start or hi != min(end, size - 1) or self.size not in (None, size):
                raise OSError(f'Incorrect byte range {lo}-{hi}/{size}, asked {start}-{end}')
            payload = reply.raw.read(hi - lo + 2)
            self.downloaded += len(payload)
            if len(payload) != hi - lo + 1:
                raise OSError('Unexpected HTTP byte count')
        self.size = size
        self.blocks[index] = payload
        if len(self.blocks) > 16:
            self.blocks.popitem(last=False)
        return payload

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=SEEK_SET):
        position = {SEEK_SET: 0, SEEK_CUR: self.position, SEEK_END: self.size}[whence] + offset
        if position < 0:
            raise ValueError('Negative seek')
        self.position = position
        return self.position

    def read(self, count=-1):
        remaining = max(0, self.size - self.position)
        count = remaining if count < 0 else min(count, remaining)
        if count > self.limit:
            raise OSError('Refusing an oversized HDF5 read')
        parts = []
        while count:
            index, offset = divmod(self.position, self.block_size)
            data = self.block(index)
            n = min(count, len(data) - offset)
            assert n > 0
            parts.append(data[offset:offset + n])
            count -= n
            self.position += n
        return b''.join(parts)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def close(self):
        self.session.close()
        super().close()
