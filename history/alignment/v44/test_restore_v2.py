"""CPU regression for the exact erroneous fresh-versus-resume predicate."""
import json
import os
from pathlib import Path
from .common import BASE, now, write
from .restore_contract_v2 import check_restore, location


def main():
    checks = []
    opt = object()
    for start, target in [(0,16), (0,512), (0,5000), (5000,10000), (10000,15000), (15000,20000)]:
        out = location('delta', 'smoke16' if target == 16 else 'smallfit512' if target == 512 else 'full'+str(target))
        resume = Path('/tmp/v44_start.pt') if start else None
        for _ in range(2):
            assert check_restore(out/'latest.pt', target, opt, start=start, target=target, resume=resume, out=out) == 'internal_endpoint_test'
        if start:
            assert check_restore(resume, start, opt, start=start, target=target, resume=resume, out=out) == 'external_resume'
        checks.append({'start':start, 'target':target, 'two_endpoint_restores':True})
        for path, bad_step, bad_opt in [(out/'latest.pt',target+1,opt), (Path('/tmp/unrelated.pt'),start,opt), (out/'latest.pt',target,None)]:
            try:
                check_restore(path,bad_step,bad_opt,start=start,target=target,resume=resume,out=out)
            except AssertionError:
                pass
            else:
                raise AssertionError('Malformed restore was accepted')
    old = json.loads((BASE/'failures/restore_origin_attempt0/jobs.json').read_text())
    for arm,job in [('zero',old['zero_smoke16']),('delta',old['delta_smoke16'])]:
        folder = BASE/'outputs'/f'{arm}_smoke16_attempt0'/'warm_theia/seed0'
        state = json.loads((folder/'status.json').read_text())
        assert state['status']=='failed' and state['updates_completed']==16 and 'state[\'step\'] == start' in state['error']
        assert len((folder/'updates.jsonl').read_text().splitlines())==16
    write(BASE/'restore_contract_v2_test.json', dict(status='completed',utc=now(),CPU_job=os.environ.get('SLURM_JOB_ID'),
        checks=checks, malformed_restore_rejections=18, original_failures_preserved=True,
        optimizer_updates=0,GPU_compute=False,real_GPU_restoration_still_required=True))


if __name__ == '__main__':
    main()
