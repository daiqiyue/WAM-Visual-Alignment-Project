"""Run the locked audit with the cluster-provided copy of threadpoolctl."""

import importlib.util
from pathlib import Path
import sys

from v33.common import sha


THREADPOOL = Path('/usr/local/pace-apps/manual/packages/anaconda3/2023.03/lib/python3.10/site-packages/threadpoolctl.py')


if __name__ == '__main__':
    spec = importlib.util.spec_from_file_location('threadpoolctl', THREADPOOL)
    assert spec.loader is not None
    dependency = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = dependency
    spec.loader.exec_module(dependency)
    print('AUDIT_THREADPOOL_SOURCE', THREADPOOL, sha(THREADPOOL), flush=True)
    from .probe import audit

    audit(*sys.argv[1:])
