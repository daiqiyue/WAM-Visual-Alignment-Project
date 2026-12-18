"""Read the pinned official ZIP by HTTP ranges; extract selected scene dependencies.

Existing LIBERO files are symlinked into an isolated asset tree and CRC-checked
against the official Plus archive whenever referenced. No 6.4GB ZIP copy is saved.
"""
import ast
import argparse
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import posixpath
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import zlib

ROOT=Path(__file__).resolve().parents[2]


class RangeReader(io.RawIOBase):
    def __init__(self,url,size):self.url=url;self.size=size;self.position=0;self.downloaded=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        self.position=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        return self.position
    def read(self,n=-1):
        if n<0:n=self.size-self.position
        n=min(n,self.size-self.position)
        if n<=0:return b''
        assert n<=250_000_000 and self.downloaded+n<2_000_000_000,'Range budget exceeded'
        start=self.position;end=start+n-1
        request=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}'})
        with urllib.request.urlopen(request,timeout=120) as response:
            assert response.status==206, f'Range unsupported: HTTP {response.status}'
            actual=response.headers.get('Content-Range','')
            assert actual==f'bytes {start}-{end}/{self.size}',f'Unexpected content range {actual}'
            data=response.read(n+1)
        assert len(data)==n
        self.position+=len(data);self.downloaded+=len(data)
        return data


def main():
    p=argparse.ArgumentParser();p.add_argument('--scope',choices=['development','formal_subset'],default='development');args=p.parse_args()
    inventory=json.loads((ROOT/'alignment/evidence/plus_asset_inventory.json').read_text())
    spec=next(x for x in inventory['files'] if x['name']=='assets.zip')
    url=f"https://huggingface.co/datasets/{inventory['repo_id']}/resolve/{inventory['revision']}/assets.zip"
    reader=RangeReader(url,spec['size'])
    out=ROOT/'alignment/assets/libero_plus';out.mkdir(parents=True,exist_ok=True)
    original=ROOT/'phase1/vendor/LIBERO/libero/libero/assets'
    for path in original.rglob('*'):
        dest=out/path.relative_to(original)
        if path.is_dir():dest.mkdir(parents=True,exist_ok=True)
        elif not dest.exists():dest.symlink_to(path)
    source=ROOT/'alignment/vendor/LIBERO-plus/libero/libero'
    manifest=json.loads((ROOT/'alignment/evaluation_manifest.json').read_text())
    classes={}
    for path in (source/'envs/problems').glob('*.py'):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node,ast.ClassDef):
                for d in ast.walk(node):
                    if isinstance(d,ast.Dict):
                        for k,v in zip(d.keys,d.values):
                            if isinstance(k,ast.Constant) and k.value=='scene_xml' and isinstance(v,ast.Constant):classes[node.name.lower()]=v.value
    scenes=set()
    # Asset extraction does not run a policy or expose success labels.
    for task in manifest[args.scope]:
        file=source/'bddl_files/libero_10'/(task['name'].split('_view_')[0]+'.bddl')
        problem=re.search(r'\(problem\s+([^\s)]+)',file.read_text()).group(1).lower()
        assert problem in classes,(problem,file)
        scenes.add(classes[problem])
    report={'repository':inventory['repo_id'],'revision':inventory['revision'],
            'archive_bytes':spec['size'],'evaluation_manifest':manifest['identity_sha256'],
            'scope':args.scope+' referenced scenes/textures; shared original assets',
            'files':[],'new_bytes':0,'status':'running'}
    report_path=ROOT/('alignment/plus_asset_manifest.json' if args.scope=='development' else 'alignment/plus_formal_asset_manifest.json')
    def save():report['http_bytes_received']=reader.downloaded;report_path.write_text(json.dumps(report,indent=2)+'\n')
    try:
        with zipfile.ZipFile(reader) as archive:
            lookup={}
            for info in archive.infolist():
                parts=PurePosixPath(info.filename).parts
                if 'assets' in parts:lookup['/'.join(parts[parts.index('assets')+1:])]=info
            save()
            visited=set()
            def fetch(name):
                name=posixpath.normpath(name)
                assert not name.startswith(('../','/')) and name not in ['.','..']
                if name in visited:return
                visited.add(name);info=lookup[name];dest=out/name
                if dest.exists():
                    data=dest.read_bytes()
                    if len(data)==info.file_size and zlib.crc32(data)&0xffffffff==info.CRC:
                        report['files'].append({'name':name,'bytes':len(data),'crc32':info.CRC,'status':'reused_official_crc_match'})
                    else:data=None
                else:data=None
                if data is None:
                    assert report['new_bytes']+info.file_size<1_500_000_000,'Selective asset budget exceeded'
                    data=archive.read(info)  # zipfile verifies CRC on the uncompressed entry
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    if dest.is_symlink():dest.unlink()  # remove this overlay link only
                    temp=dest.with_suffix(dest.suffix+'.partial');temp.write_bytes(data);temp.replace(dest)
                    report['new_bytes']+=len(data)
                    report['files'].append({'name':name,'bytes':len(data),'crc32':info.CRC,'sha256':hashlib.sha256(data).hexdigest(),'status':'downloaded_crc_verified'})
                    print('Extracted',name,len(data),flush=True)
                save()
                if name.endswith('.xml'):
                    tree=ET.fromstring(data)
                    for node in tree.iter():
                        file=node.get('file')
                        if file:
                            dependency=posixpath.normpath(posixpath.join(posixpath.dirname(name),file))
                            if dependency in lookup:fetch(dependency)
                            else:raise FileNotFoundError(f'Archive dependency unresolved: {name} -> {file}')
            for name in sorted(scenes):fetch(name)
        report['status']='completed'
    except Exception as error:report['status']='failed';report['error']=f'{type(error).__name__}: {error}';raise
    finally:save()


if __name__=='__main__':main()
