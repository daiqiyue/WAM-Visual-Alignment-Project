"""Recover the JSON report without changing the frozen scorer or rerunning a policy."""

import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..camera_geometry_gate.qualify import read, sha, write
from . import confirm


def main():
    home = confirm.HERE
    dest = home/f"report_CPU_{os.environ['SLURM_JOB_ID']}"
    old_report, old_csv = home/'verified.json', home/'paired.csv'
    assert old_report.is_file() and old_report.stat().st_size == 0 and old_csv.is_file()
    assert 'Object of type bool_ is not JSON serializable' in (home/'dispatch-7609559.log').read_text()
    dest.mkdir()

    def compatible(path, value):
        assert path == dest/'verified.json'
        practical = value['practical']
        assert all(isinstance(v,(bool,np.bool_)) for v in practical.values())
        write(path,dict(value,practical={k:bool(v) for k,v in practical.items()}))

    # Only the output destination and JSON boolean representation differ.
    with patch.object(confirm,'HERE',dest), patch.object(confirm,'write',compatible):
        confirm.report()
    repaired = dest/'verified.json'
    assert read(repaired)['csv'] == sha(old_csv) == sha(dest/'paired.csv')
    assert read(repaired)['lock'] == sha(confirm.LOCK)
    assert len(read(repaired)['rows']) == 159
    old_report.rename(dest/'empty_verified_7609559.json')
    os.link(repaired,old_report)
    write(dest/'recovery.json',dict(frozen_scorer=sha(Path(confirm.__file__)),source=sha(Path(__file__)),
          report=sha(old_report), paired_csv=sha(old_csv), original_csv_identical=True, original_job=7609559,
          evaluated_cases=159, additional_policy_rollouts=0, plus_training_inputs=0))
    print('Recovered all 159 existing pairs without new trials',flush=True)


if __name__ == '__main__':
    main()
