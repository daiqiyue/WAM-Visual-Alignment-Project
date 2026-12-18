"""Retry complete scans after a known atomic .partial replacement."""
import os
from pathlib import Path
import time

RETRIES=[]


def once(root):
    root=Path(root)
    if not root.exists():return 0
    total=0
    def fail(error):raise error
    for directory,folders,files in os.walk(root,followlinks=False,onerror=fail):
        paths=[Path(directory),*[Path(directory)/f for f in files],
               *[Path(directory)/f for f in folders if (Path(directory)/f).is_symlink()]]
        for path in paths:total+=path.lstat().st_blocks*512
    return total


def used_bytes(root):
    root=Path(root)
    for attempt in range(8):
        try:return once(root)
        except FileNotFoundError as error:
            missing=Path(error.filename)
            if not missing.is_relative_to(root) or '.partial' not in missing.name or attempt==7:raise
            # Do not skip the missing partial: its final name may not have
            # appeared in that traversal. Restart the entire bounded scan.
            RETRIES.append(dict(path=str(missing),attempt=attempt+1))
            time.sleep(.01)
    raise AssertionError('Unreachable bounded scan retry')
