from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,sys
ROOT=Path(__file__).resolve().parents[2]
for p in [ROOT/'alignment',ROOT/'alignment/scripts',ROOT/'phase1',ROOT/'phase1/scripts']:
 sys.path.insert(0,str(p))
BASE=ROOT/'alignment/v3'
def write(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 temp=path.with_suffix(path.suffix+f'.partial.{os.getpid()}');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def freeze(path,value):
 value={**value,'identity_sha256':digest(value)}
 if Path(path).exists():assert json.loads(Path(path).read_text())==value,'Immutable v3 file already differs'
 else:write(path,value)
 return value
def utc():return datetime.now(timezone.utc).isoformat()
