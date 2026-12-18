"""Add only the three failed-case asset closures, preserving all existing bytes."""
from pathlib import Path,PurePosixPath
import hashlib
import json
import os
import posixpath
import traceback
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import zlib
from prepare_plus_assets import RangeReader
from v33.common import ROOT,SHARED,now,sha,write
from v34 import safe_storage

BASE=Path(__file__).resolve().parent
OUTPUT=SHARED/'assets/cosmos_visual_alignment/evaluation_scope_20261115/additional_plus_assets'
OVERLAY=ROOT/'alignment/assets/libero_plus'
ROOTS=[
 'scenes/kitchen250/kitchen_table_FabricCanvas001_COL_VAR1_4K.xml',
 'scenes/lights/kitchen_light_sync_modified_1017.xml',
 'new_objects/bottle_of_aspirin/psvktc/usd/MJCF/psvktc.xml',
]


def main():
    safe_storage.BASE=BASE;safe_storage.storage_check(1_500_000_000)
    inventory=json.loads((ROOT/'alignment/evidence/plus_asset_inventory.json').read_text())
    entry=next(r for r in inventory['files'] if r['name']=='assets.zip')
    reader=RangeReader(f"https://huggingface.co/datasets/{inventory['repo_id']}/resolve/{inventory['revision']}/assets.zip",entry['size'])
    report=dict(status='running',utc=now(),CPU_job=os.environ['SLURM_JOB_ID'],roots=ROOTS,
        repository=inventory['repo_id'],revision=inventory['revision'],archive_sha256_reference=entry['lfs']['sha256'],
        whole_archive_downloaded_or_hashed=False,files=[],new_bytes=0,existing_assets_replaced=0,new_policy_rollouts=0,
        source_script_sha256=sha(__file__),validation='entry CRC32 plus localSHA256; no fullarchive SHAclaim')
    path=BASE/'missing_assets_report.json';assert not path.exists()
    def save():report['http_payload_bytes_received']=reader.downloaded;write(path,report)
    save()
    try:
        with zipfile.ZipFile(reader) as archive:
            lookup={}
            for info in archive.infolist():
                parts=PurePosixPath(info.filename).parts
                if 'assets' in parts:lookup['/'.join(parts[parts.index('assets')+1:])]=info
            visited=set()
            def fetch(name):
                name=posixpath.normpath(name)
                assert name not in ('.','..') and not name.startswith(('../','/'))
                if name in visited:return
                visited.add(name);assert name in lookup,('Pinned archive dependency missing',name)
                info=lookup[name];alias=OVERLAY/name;target=OUTPUT/name
                if alias.exists():
                    data=alias.read_bytes()
                    assert len(data)==info.file_size and zlib.crc32(data)&0xffffffff==info.CRC,('Existingasset differs; preserved',name)
                    state='reused_existing_official_CRC_match'
                else:
                    assert not alias.is_symlink(),('Danglingexistingalias preserved',str(alias))
                    assert report['new_bytes']+info.file_size<=1_500_000_000
                    if target.exists():
                        data=target.read_bytes();assert len(data)==info.file_size and zlib.crc32(data)&0xffffffff==info.CRC
                        state='reused_separate_recovery_asset'
                    else:
                        data=archive.read(info);assert len(data)==info.file_size and zlib.crc32(data)&0xffffffff==info.CRC
                        target.parent.mkdir(parents=True,exist_ok=True)
                        partial=target.with_suffix(target.suffix+'.partial.scope');partial.write_bytes(data);partial.replace(target)
                        report['new_bytes']+=len(data);state='new_selective_entry_CRC_verified'
                    alias.parent.mkdir(parents=True,exist_ok=True);alias.symlink_to(target)
                report['files'].append(dict(name=name,bytes=len(data),CRC32=info.CRC,SHA256=hashlib.sha256(data).hexdigest(),status=state,path=str(alias),physical_path=str(alias.resolve())))
                save()
                if name.endswith('.xml'):
                    tree=ET.fromstring(data);compiler=tree.find('compiler')
                    attrs=compiler.attrib if compiler is not None else {}
                    for node in tree.iter():
                        for key,file in node.attrib.items():
                            if key not in ['file','fileup','filedown','fileleft','fileright','filefront','fileback']:continue
                            directory=attrs.get('meshdir',attrs.get('assetdir','')) if node.tag=='mesh' else attrs.get('texturedir',attrs.get('assetdir','')) if node.tag=='texture' else ''
                            fetch(posixpath.normpath(posixpath.join(posixpath.dirname(name),directory,file)))
            for name in ROOTS:fetch(name)
        report.update(status='completed',utc=now(),dependency_files=len(visited))
    except Exception:
        report.update(status='failed',error=traceback.format_exc(),existing_assets_replaced=0);raise
    finally:save()


if __name__=='__main__':main()
