"""Observe one authorized full job; only dispatch CPU readers for durable points."""
import datetime
import json
from pathlib import Path
import subprocess
import time

HERE=Path(__file__).resolve().parent
OUTPUT=HERE.parent/'outputs/fixed_C0_5000_attempt0/native_official_memory/seed0'
GPU_JOB='6911229'


def state():
    value=subprocess.check_output(['squeue','-h','-j',GPU_JOB,'-o','%T'],text=True).strip()
    if value:return value
    lines=subprocess.check_output(['sacct','-n','-P','-j',GPU_JOB,'--format=JobID,State'],text=True)
    return next(row.split('|')[1] for row in lines.splitlines() if row.split('|')[0]==GPU_JOB)


def main():
    started=time.monotonic();previous=None
    while time.monotonic()-started<4*3600:
        try:current=state()
        except (subprocess.SubprocessError,StopIteration):
            print('Transient state observation failure; no model job restarted.',flush=True);time.sleep(30);continue
        rows=[];path=OUTPUT/'updates.jsonl'
        if path.exists():
            for line in path.read_text().splitlines():
                try:rows.append(json.loads(line))
                except json.JSONDecodeError:break
        bucket=len(rows)//500
        if bucket!=previous:
            print(json.dumps(dict(checked_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),GPU_job=GPU_JOB,state=current,actual_updates=len(rows))),flush=True);previous=bucket
        for step in [1000,2500]:
            claim=HERE/f'milestone{step}_submission.json'
            if claim.exists() or len(rows)<step:continue
            paths=[OUTPUT/f'validation_{step:05d}.json',OUTPUT/f'C0_reference_stability_{step:05d}.json',OUTPUT/f'step_{step:05d}_locked.pt']
            if not all(p.exists() for p in paths):continue
            try:validation=json.loads(paths[0].read_text());stable=json.loads(paths[1].read_text())
            except json.JSONDecodeError:continue
            assert validation['windows']==20 and validation['episodes']==10 and stable['passed']
            instrumentation=OUTPUT/f'validation{step}_instrumentation.json'
            if step==1000:
                if not instrumentation.exists():continue
                try:proof=json.loads(instrumentation.read_text())
                except json.JSONDecodeError:continue
                assert proof['passed'] and proof['RNG_unchanged'] and proof['module_modes_restored']
            record=dict(state='claiming_CPU_existing_curves',step=step,GPU_job=GPU_JOB,new_GPU_jobs=0,new_validation_computation=0,new_rollouts=0,
                        extra_RNG_mode_instrumentation='actual passed' if step==1000 else 'unavailable; native core2500 emits no extra file; fixed-C0 stability proof actual')
            with claim.open('x') as stream:stream.write(json.dumps(record,indent=2)+'\n')
            job=subprocess.check_output(['sbatch','--parsable',f'--export=ALL,V20_THROUGH={step}',str(HERE/'curves.sbatch')],text=True).strip().split(';')[0];assert job.isdigit()
            record.update(state='CPU_reader_submitted_after_actual_measurement',CPU_job=job);claim.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record),flush=True)
        if all((HERE/f'milestone{step}_submission.json').exists() for step in [1000,2500]):
            print('Both existing intermediate measurements dispatched; full reader is separately gated.',flush=True);return
        if any(current.startswith(x) for x in ['FAILED','CANCELLED','TIMEOUT','NODE_FAIL','OUT_OF_MEMORY','PREEMPTED','COMPLETED']):
            raise RuntimeError('Terminal full job before expected durable points: '+current)
        time.sleep(30)
    print('Observer interval ended; model/evaluation untouched.',flush=True)


if __name__=='__main__':main()
