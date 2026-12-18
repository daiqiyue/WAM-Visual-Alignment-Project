"""Preserve the frozen science probe; override only its execution folder and target shape."""
from pathlib import Path
import traceback
from v33.common import now, write
from v63 import probe
from .teacher import BatchDimTeacher

BASE = Path(__file__).resolve().parent


def main():
    probe.BASE = BASE
    probe.FrozenCSATeacher = BatchDimTeacher
    try:
        probe.main()
    except Exception:
        write(BASE/'probe_failure.json',dict(status='failed_readonly_probe_no_policy_training',
              utc=now(),error=traceback.format_exc()))
        raise


if __name__=='__main__':main()
