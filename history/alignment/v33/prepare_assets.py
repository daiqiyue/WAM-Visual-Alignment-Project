"""Complete only locked v3 scene dependencies from the pinned official archive."""
from .common import ROOT, BASE, sha, digest, write, now, storage_check
from .common import now as utc
import json, hashlib
from pathlib import Path
import ast, posixpath, re, xml.etree.ElementTree as ET, zipfile, zlib
from prepare_plus_assets import RangeReader

def main():
 protocol=json.loads((BASE/'experiment_plan.json').read_text())
 assert digest({k:v for k,v in protocol.items() if k!='identity_sha256'})==protocol['identity_sha256']
 source=ROOT/'alignment/vendor/LIBERO-plus/libero/libero';out=ROOT/'alignment/assets/libero_plus'
 classes={}
 for path in (source/'envs/problems').glob('*.py'):
  for node in ast.parse(path.read_text()).body:
   if isinstance(node,ast.ClassDef):
    for child in ast.walk(node):
     if isinstance(child,ast.Dict):
      for key,value in zip(child.keys,child.values):
       if isinstance(key,ast.Constant) and key.value=='scene_xml' and isinstance(value,ast.Constant):classes[node.name.lower()]=value.value
 scenes=set();cases=[]
 for spec in [case['spec'] for case in protocol['evaluation']['cases'] if case['suite'] != 'clean']:
  bddl=source/'bddl_files/libero_10'/(spec['name'].split('_view_')[0]+'.bddl')
  problem=re.search(r'\(problem\s+([^\s)]+)',bddl.read_text()).group(1).lower()
  scene=classes[problem];scenes.add(scene);cases.append({'id':spec['id'],'scene':scene,'bddl_sha256':hashlib.sha256(bddl.read_bytes()).hexdigest()})
 storage_check(1_500_000_000)
 inventory=json.loads((ROOT/'alignment/evidence/plus_asset_inventory.json').read_text());archive_spec=next(x for x in inventory['files'] if x['name']=='assets.zip')
 reader=RangeReader(f"https://huggingface.co/datasets/{inventory['repo_id']}/resolve/{inventory['revision']}/assets.zip",archive_spec['size'])
 report={'created_UTC':utc(),'status':'running','protocol':protocol['identity_sha256'],'repository':inventory['repo_id'],'revision':inventory['revision'],'archive_sha256_reference':archive_spec['lfs']['sha256'],'whole_archive_downloaded_or_hashed':False,'validation':'official ZIP entry CRC32 plus local SHA256; pinned inventory archive digest is a reference, not a new whole-archive verification','cases':cases,'missing_scenes_before':[n for n in sorted(scenes) if not (out/n).exists()],'files':[],'new_bytes':0,'evaluation_code_weights_cases_unchanged':True}
 dest_report=BASE/'plus_asset_manifest.json'
 def save():report['http_bytes_received']=reader.downloaded;write(dest_report,report)
 save()
 try:
  with zipfile.ZipFile(reader) as archive:
   lookup={}
   for info in archive.infolist():
    parts=Path(info.filename).parts
    if 'assets' in parts:lookup['/'.join(parts[parts.index('assets')+1:])]=info
   visited=set()
   def fetch(name):
    name=posixpath.normpath(name);assert not name.startswith(('../','/')) and name not in ('.','..')
    if name in visited:return
    visited.add(name);info=lookup[name];path=out/name
    if path.exists():
     data=path.read_bytes();assert len(data)==info.file_size and zlib.crc32(data)&0xffffffff==info.CRC,('Existing asset differs; preserve and diagnose',name)
     state='reused_official_crc_match'
    else:
     data=archive.read(info);assert report['new_bytes']+len(data)<1_500_000_000
     path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.partial.v33');temp.write_bytes(data);temp.replace(path)
     report['new_bytes']+=len(data);state='downloaded_official_crc_verified';print('Added',name,len(data),flush=True)
    report['files'].append({'name':name,'bytes':len(data),'crc32':info.CRC,'sha256':hashlib.sha256(data).hexdigest(),'status':state});save()
    if name.endswith('.xml'):
     for node in ET.fromstring(data).iter():
      if node.get('file'):fetch(posixpath.normpath(posixpath.join(posixpath.dirname(name),node.get('file'))))
   for name in sorted(scenes):fetch(name)
  report.update(status='completed',unique_scenes=len(scenes),unique_dependency_files=len(visited),completed_UTC=utc())
 except Exception as error:report.update(status='failed',error=repr(error));raise
 finally:save()
if __name__=='__main__':main()
