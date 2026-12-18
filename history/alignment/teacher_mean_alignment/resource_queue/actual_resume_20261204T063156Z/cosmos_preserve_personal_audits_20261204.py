"""Lossless hardlink consolidation of immutable generated audit copies only."""
from pathlib import Path
import os,json,hashlib,stat,time,collections,datetime
ROOT=Path('/path/to/Conv_AI')
HERE=ROOT/'alignment/teacher_mean_alignment/resource_queue'
TMP=Path('/tmp/cosmos_preserve_personal_audits_20261204')
TMP.mkdir(exist_ok=True)

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(1048576),b''):h.update(x)
 return h.hexdigest()

def info(p):
 s=p.lstat()
 assert stat.S_ISREG(s.st_mode) and s.st_uid==os.getuid()
 return dict(device=s.st_dev,inode=s.st_ino,size=s.st_size,mtime_ns=s.st_mtime_ns,allocated=s.st_blocks*512,links=s.st_nlink,uid=s.st_uid,gid=s.st_gid,mode=stat.S_IMODE(s.st_mode))

def attrs(p):
 return {n:os.getxattr(p,n).hex() for n in sorted(os.listxattr(p))}

names=json.loads(Path('/tmp/cosmos_resume_immutable_audit_paths_20261204.json').read_text())['paths']
by=collections.defaultdict(list);seen=set();skipped=[]
for n in names:
 p=Path(n);parts=p.relative_to(ROOT/'alignment').parts
 if parts[0] in {'v3','v4','v5','teacher_mean_alignment','policy_reference_alignment'} or any('snapshot' in s.lower() for s in parts) or p.is_symlink():continue
 try:
  s=info(p)
  if s['mtime_ns']>time.time_ns()-86400*10**9 or s['size']<1024:continue
  key=(s['device'],s['inode'])
  if key in seen:continue
  seen.add(key);a=attrs(p);by[(s['device'],s['size'],s['mode'],s['uid'],s['gid'],json.dumps(a,sort_keys=True))].append({'path':n,'identity':s,'attrs':a})
 except OSError as e:skipped.append({'path':n,'error':str(e)})
planned=[]
for group in by.values():
 if len(group)<2:continue
 hashes=collections.defaultdict(list)
 for v in group:
  p=Path(v['path']);before=info(p);h=sha(p);assert info(p)==before
  hashes[h].append(v)
 for h,vs in hashes.items():
  if len(vs)<2:continue
  vs.sort(key=lambda v:(-v['identity']['links'],v['identity']['mtime_ns'],v['path']))
  duplicates=[v for v in vs[1:] if v['identity']['links']==1]
  if duplicates:planned.append({'sha256':h,'canonical':vs[0],'duplicates':duplicates})
plan={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'fully_hashed_immutable_audit_duplicate_plan','groups':planned,'allocated_reclaimable_bytes':sum(v['identity']['allocated'] for g in planned for v in g['duplicates']),'skipped':skipped,'unique_contents_to_remove':0,'original_names_and_bytes_preserved':True,'mtime_semantics':'Hardlink shares canonical mtime; every original identity is saved in this plan. Archived files must only be rewritten using a temporary file and atomic replace.'}
(TMP/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
print('HASHED_PLAN',len(planned),plan['allocated_reclaimable_bytes'],flush=True)
receipts=[];released=0
with (TMP/'journal.jsonl').open('x',buffering=1) as journal:
 for g in planned:
  c=Path(g['canonical']['path']);assert sha(c)==g['sha256'] and attrs(c)==g['canonical']['attrs']
  for v in g['duplicates']:
   p=Path(v['path']);assert info(p)==v['identity'] and sha(p)==g['sha256'] and attrs(p)==attrs(c)
   temp=p.with_name('.'+p.name+'.cosmos-identical-20261204');assert not temp.exists()
   journal.write(json.dumps({'state':'before','duplicate':str(p),'canonical':str(c),'identity':v['identity'],'sha256':g['sha256']})+'\n');journal.flush();os.fsync(journal.fileno())
   try:
    os.link(c,temp,follow_symlinks=False);assert os.path.samefile(c,temp)
    assert info(p)==v['identity'];os.replace(temp,p)
   finally:
    if temp.exists():temp.unlink()
   assert os.path.samefile(c,p) and sha(p)==g['sha256'] and attrs(p)==v['attrs']
   released+=v['identity']['allocated'];r={'state':'completed','duplicate':str(p),'canonical':str(c),'sha256':g['sha256'],'original_identity':v['identity'],'current_identity':info(p)};receipts.append(r);journal.write(json.dumps(r)+'\n')
result={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'completed_lossless_immutable_audit_copy_consolidation','groups':len(planned),'duplicate_inodes_replaced':len(receipts),'allocated_bytes_released':released,'unique_contents_removed':0,'checkpoints_results_logs_source_snapshots_removed':0,'all_old_audit_paths_preserved':True,'all_old_audit_content_hashes_preserved':True,'plan_sha256':sha(TMP/'plan.json'),'journal_sha256':sha(TMP/'journal.jsonl'),'temporary_evidence_directory':str(TMP),'mtime_semantics':plan['mtime_semantics']}
(TMP/'completed.json').write_text(json.dumps(result,indent=2)+'\n')
for n in ['plan.json','journal.jsonl','completed.json']:
 dest=HERE/('personal_audit_preservation_20261204_'+n)
 assert not dest.exists();dest.write_bytes((TMP/n).read_bytes());assert sha(dest)==sha(TMP/n)
print(json.dumps(result),flush=True)
