"""Verify the three already running10000 segments; never continue training."""
import datetime
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
BASE=Path(__file__).resolve().parent
JOBS={'none':7158553,'current':7158554,'future':7158555}
def main():
    for arm,job in JOBS.items():
        raw=subprocess.check_output(['sacct','-X','-n','-P','-j',str(job),'-o','JobIDRaw,State,ExitCode'],text=True)
        row=next(s.split('|') for s in raw.splitlines() if s.split('|')[0]==str(job))
        assert row[1:3]==['COMPLETED','0:0'],f'Actual job{job} did not complete successfully: {row}; no rerun'
        original=ROOT/f'alignment/v72_native_anchor/main_outputs/{arm}_to10000_attempt0/GPU_completed.json'
        assert json.loads(original.read_text())['GPU_job'] in (job,str(job))
        proof=ROOT/f'alignment/v72_native_anchor/{arm}_10000_verified.json'
        if not proof.exists():
            with (BASE/f'{arm}_verification.log').open('x') as stream:
                cp=subprocess.run([sys.executable,'-u','-m','v72_native_anchor.verify_main','--arm',arm,'--target','10000'],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            assert cp.returncode==0,f'CPU checkpoint verification failed; inspect {arm}_verification.log; no GPU restart'
        p=json.loads(proof.read_text())
        assert p['status']=='completed' and p['target']==10000 and p['GPU_job']==job
    proofs={a:json.loads((ROOT/f'alignment/v72_native_anchor/{a}_10000_verified.json').read_text()) for a in JOBS}
    result=dict(status='completed',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_jobs=JOBS,checkpoint_step=10000,proofs=proofs,new_training_submissions=0,
        continuation='Stopped; no12500-or-higher submission',
        evaluation='Separate fixed7500 cohort; these10000 weights are not substituted')
    (BASE/'completed.json').write_text(json.dumps(result,indent=2)+'\n')
    print('All three preexisting10000 segments verified; zero continuation jobs',flush=True)
if __name__=='__main__':main()
