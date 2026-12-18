"""v4-only diagnostic outputs; completed v3 policies/results stay immutable."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,sys
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'alignment/v4';V3=ROOT/'alignment/v3'
for p in [ROOT/'alignment',ROOT/'alignment/scripts',ROOT/'phase1',ROOT/'phase1/scripts']:sys.path.insert(0,str(p))
def utc():return datetime.now(timezone.utc).isoformat()
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as stream:
  while b:=stream.read(8*1024*1024):h.update(b)
 return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def write(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+f'.partial.{os.getpid()}');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)
def frozen(path,value):
 value={**value,'identity_sha256':digest(value)}
 if Path(path).exists():assert json.loads(Path(path).read_text())==value
 else:write(path,value)
 return value
def verify_v3():
 evidence=json.loads((BASE/'plan.json').read_text())
 for name,expected in evidence['immutable_v3_sha256'].items():assert sha(ROOT/name)==expected,('v3 artifact changed',name)
 assert json.loads((ROOT/'formal_results_v3.json').read_text())['completed_valid_episodes']==3278

