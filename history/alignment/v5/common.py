from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,os,sys
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'alignment/v5'
for p in [ROOT/'alignment',ROOT/'alignment/scripts',ROOT/'phase1',ROOT/'phase1/scripts']:sys.path.insert(0,str(p))
def utc():return datetime.now(timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while x:=f.read(8*1024*1024):h.update(x)
 return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def write(p,x):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);temp=p.with_suffix(p.suffix+f'.partial.{os.getpid()}');temp.write_text(json.dumps(x,indent=2)+'\n');temp.replace(p)
def verify():
 plan=json.loads((BASE/'plan.json').read_text())
 for p,h in plan['preserved_sha256'].items():assert sha(ROOT/p)==h,('Preserved evidence changed',p)
 assert json.loads((ROOT/'formal_results_v3.json').read_text())['completed_valid_episodes']==3278
 return plan
