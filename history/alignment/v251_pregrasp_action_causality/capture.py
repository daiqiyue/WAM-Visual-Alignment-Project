"""Capture only temporary read-only diagnostic frames from a live paired renderer."""

from argparse import ArgumentParser
import os
from pathlib import Path
import shutil
from time import monotonic, sleep

import numpy as np

from v33.common import now, sha, write
from v33.evaluate import array_hash
from v227_clean_metric_geometry.depth import read
from v250_background_pregrasp_replay import render_and_score as replay


BASE = Path(__file__).resolve().parent


def run(renderer):
    assert os.environ["SLURM_JOB_ID"] == renderer
    registered = replay.BASE / "registered_plan.json"
    protocol = read(replay.PLAN)
    cases = protocol["cases_by_background"]
    directory = replay.BASE / f"GPU_{renderer}"
    target = BASE / f"temporary_{renderer}"
    target.mkdir()
    pending = {case:directory/"clean"/f"{case}.json" for case in set(cases.values())}
    pending.update({case:directory/"plus"/f"{case}.json" for case in cases})
    copied = {}
    until = monotonic()+1600
    while pending and monotonic()<until:
        roots = list(Path("/tmp").glob(f"researcher_registered_{renderer}_*"))
        assert len(roots)<=1
        if roots:
            for case,reference in list(pending.items()):
                source = roots[0]/f"{case}.npz"
                if not reference.is_file() or not source.is_file():
                    continue
                proof = read(reference)
                assert proof["case"] == case and proof["start_exact"] and proof["frozen_plan"] == protocol["identity_sha256"]
                with np.load(source,allow_pickle=False) as data:
                    for lead,r in proof["frames"].items():
                        assert [array_hash(data[f"{lead}_{k}"]) for k in ("image","wrist")] == r["rgb"]
                        assert array_hash(data[f"{lead}_pose"]) == r["proprio"]
                local = target/f"{case}.npz"
                shutil.copyfile(source,local)
                assert sha(source)==sha(local)
                copied[case]=dict(file=str(local),sha256=sha(local),renderer_receipt=str(reference),renderer_receipt_sha256=sha(reference))
                del pending[case]
            print("TEMPORARY_DIAGNOSTIC_CASES",len(copied),flush=True)
        if pending:
            sleep(5)
    assert len(copied)==60 and not pending
    write(BASE/f"capture_{renderer}.json",dict(utc=now(),renderer=renderer,render_plan=protocol["identity_sha256"],
          registered_plan_sha256=sha(registered),capture_source_sha256=sha(__file__),temporary_only=True,
          no_plus_fit=True,files=copied))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("renderer")
    run(p.parse_args().renderer)
