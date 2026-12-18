"""Continue the same pinned layout closure using a bounded number of ZIP range requests."""

import csv
import os
from pathlib import Path, PurePosixPath
from unittest.mock import patch
from zipfile import ZipFile
from zlib import crc32

from . import confirmatory_capacity as capacity
from .layout_dependencies import (
    ASSETS, CHOICE, DERIVED, FETCH, HERE, READY, RESERVED, STAGE, RangeReader,
    archive_info, earlier, indexed, missing_local, publish, read, sha, write,
)
from research_week_20261204.joint_action_selection.preserve import CAP, TEAM, disk_use


class BufferedRanges(RangeReader):
    def __init__(self,url,size):
        super().__init__(url,size)
        self.start = 0
        self.data = b''
        self.requests = 0

    def fetch(self,start,end):
        self.seek(start)
        self.data = self.network(end-start)
        self.start = start

    def network(self,n):
        self.requests += 1
        return super().read(n)

    def read(self,n=-1):
        length = self.size-self.position if n<0 else min(n,self.size-self.position)
        offset = self.position-self.start
        if 0<=offset and offset+length<=len(self.data):
            self.position += length
            return self.data[offset:offset+length]
        return self.network(n)


def batches(infos, offsets, final):
    ends = dict(zip(offsets,[*offsets[1:],final],strict=True))
    current = []
    for info in sorted(infos,key=lambda x:x.header_offset):
        start = info.header_offset
        end = ends[start]
        if current and (start-high>64*1024 or end-low>16*1024**2):
            yield low, high, current
            current = []
        if not current:
            low = start
        high = end
        current.append(info)
    if current:
        yield low, high, current


def valid(data, record):
    return len(data)==record['archive_bytes'] and crc32(data)&0xffffffff==record['CRC32']


def install(job):
    selected, contract = read(CHOICE), read(FETCH)
    assert contract['selection']==sha(CHOICE) and selected['scored_rollouts']==0
    receipt = HERE/f'post_route_layout_resume_{job}.json'
    if not READY.exists():
        upstream, item, url = archive_info()
        assert (contract['revision'],contract['upstream_archive_sha256'])==(upstream['revision'],item['lfs']['sha256'])
        needed = {k:r for k,r in contract['asset_files'].items() if r['state']=='missing'}
        assert disk_use(TEAM)+contract['needed_bytes']+RESERVED+1_000_000<CAP
        staged, todo = set(), set()
        for name, record in needed.items():
            relative = PurePosixPath(name)
            assert not relative.is_absolute() and '..' not in relative.parts
            src = STAGE/name
            if src.exists() and valid(src.read_bytes(),record):
                staged.add(name)
                continue
            if os.path.lexists(src):
                failed = HERE/f'partial_{job}'/name
                failed.parent.mkdir(parents=True,exist_ok=True)
                assert not failed.exists()
                src.rename(failed)
            todo.add(name)

        ranges = BufferedRanges(url,item['size'])
        with ranges, ZipFile(ranges) as archive:
            lookup = indexed(archive)
            offsets = sorted(x.header_offset for x in archive.infolist())
            assert len(offsets)==len(set(offsets))
            inverse = {lookup[name].filename:name for name in todo}
            chunks = list(batches((lookup[k] for k in todo),offsets,archive.start_dir))
            print('Official entries reused',len(staged),'remaining',len(todo),'ranges',len(chunks),flush=True)
            assert sum(end-start for start,end,_ in chunks)<256*1024**2
            for index,(start,end,entries) in enumerate(chunks,1):
                ranges.fetch(start,end)
                for entry in entries:
                    name = inverse[entry.filename]
                    payload = archive.read(entry)
                    assert valid(payload,needed[name]), name
                    src = STAGE/name
                    src.parent.mkdir(parents=True,exist_ok=True)
                    temp = src.with_name(src.name+f'.{job}.part')
                    with temp.open('xb') as dst:
                        dst.write(payload)
                    temp.rename(src)
                print('Verified official range',index,'of',len(chunks),'members',len(entries),flush=True)
        copied = {str(STAGE/name):sha(STAGE/name) for name in needed}
        publish(STAGE,copied,'post_route_holdout_layout_assets','shared_receipt.json',reserved_bytes=RESERVED)
        for name in needed:
            dest = ASSETS/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not os.path.lexists(dest):
                dest.symlink_to((STAGE/name).resolve())
            assert sha(dest)==copied[str(STAGE/name)]
        assert not missing_local(selected['roots'])
        covered = {k['case']['name'] for v in selected['candidates'].values() for k in v}
        with earlier.ASSET_COVERAGE.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            if row['name'] in covered:
                row['local_custom_object_files_complete'] = 'True'
        if not DERIVED.exists():
            with DERIVED.open('x',newline='') as stream:
                writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        else:
            with DERIVED.open(newline='') as stream:
                assert list(csv.DictReader(stream))==rows
        proof = dict(selection=sha(CHOICE), fetched=sha(FETCH), derived_inventory=sha(DERIVED),
                     valid_layouts=len(covered), previously_staged_files=len(staged), downloaded_files=len(todo),
                     payload_bytes=sum(r['archive_bytes'] for r in needed.values()),
                     upstream_bytes_received=ranges.downloaded, range_requests=ranges.requests,
                     original_assets_replaced=0, scored_rollouts=0, shared_receipt=sha(STAGE/'shared_receipt.json'))
        write(receipt,proof)
        write(READY,proof)
    else:
        assert read(READY)['selection']==sha(CHOICE)
    report = HERE/'post_route_capacity_after_assets.json'
    sealed = HERE/'post_route_reservation_after_assets.json'
    if not report.exists():
        with patch.object(earlier,'ASSET_COVERAGE',DERIVED), patch.multiple(capacity,OUTPUT=report,SEALED=sealed):
            capacity.main()


if __name__=='__main__':
    install(os.environ['SLURM_JOB_ID'])
