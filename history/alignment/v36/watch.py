"""CPU-only observation; never launches or changes policy training."""
import json
from pathlib import Path
import subprocess
import time

from v33.common import ROOT, now, write
from . import progress

BASE = ROOT / 'alignment/v36'


def main():
    last = None
    while True:
        try:
            progress.main()
            state = json.loads((BASE / 'STATUS.json').read_text())
            milestones = {k: v['actual_updates'] // 1000 for k, v in state['training'].items()}
            if any(v['actual_updates'] for v in state['training'].values()) and milestones != last:
                subprocess.check_call([str(ROOT / 'phase1/envs/models/bin/python'), '-m', 'v36.analyze_pilot'])
                last = milestones
            if state['qualification_status'] == 'failed' or any(v['status'] == 'failed' for v in state['training'].values()):
                write(BASE / 'watch_status.json', dict(status='needs_recovery', utc=now(),
                    policy_jobs_left_unchanged=True, training_success_not_imputed=True))
                return
            if all(v['status'] == 'completed' for v in state['training'].values()):
                subprocess.check_call([str(ROOT / 'phase1/envs/models/bin/python'), '-m', 'v36.analyze_pilot'])
                write(BASE / 'watch_status.json', dict(status='pilot_completed_requires_review', utc=now(),
                    no_automatic_20k_extension=True, new_rollouts=0))
                return
            write(BASE / 'watch_status.json', dict(status='running', utc=now(),
                actual_updates={k: v['actual_updates'] for k, v in state['training'].items()}))
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            write(BASE / 'watch_status.json', dict(status='observation_retry', utc=now(),
                error=str(error), policy_jobs_left_unchanged=True))
        time.sleep(60)


if __name__ == '__main__':
    main()
