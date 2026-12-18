"""Resume matched clean extraction using standard HTTP backoff and per-episode receipts."""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from unittest.mock import patch
import os
import sys

import numpy as np

from ..background_carry_correction import early_visual
from ..camera_geometry_gate.qualify import read, sha, write
from . import extract


CACHE = extract.HERE / "recovery_cache"
WIDTH = 1024 * 1024


def retry_after(value):
    if not value:
        return 0
    if value.isdecimal():
        return int(value)
    try:
        date = parsedate_to_datetime(value)
        return max(0, (date - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return 0


class RecoverableRange(early_visual.RetryRangeFile):
    def checked_request(self, *args, **kwargs):
        params = dict(kwargs.get("params", {}), range_width_bytes=WIDTH)
        response = self.standard_request(*args, **dict(kwargs, params=params))
        self.wait_for = retry_after(response.headers.get("Retry-After")) if response.status_code == 429 else 0
        return response

    def block(self, index):
        if not hasattr(self, "standard_request"):
            assert self.size is None and index == 0
            self.block_size = WIDTH
            self.standard_request = self.session.get
            self.session.get = self.checked_request
        for fallback in (30, 60, 120, 240, None):
            self.wait_for = 0
            try:
                return super().block(index)
            except OSError as error:
                if fallback is None or "range response, received 429" not in str(error):
                    raise
                pause = max(self.wait_for, fallback)
                print("Clean HDF5 server asked to slow down. Waiting", pause, "seconds", flush=True)
                sleep(pause)


def recover(task):
    design = extract.locked()
    source = extract.LOCK
    identity = sha(source)
    scope = CACHE / identity / f"task_{task}"
    scope.mkdir(parents=True, exist_ok=True)
    selected = {r["episode"]: r for r in design["tasks"][str(task)]["records"]}
    original = extract.episode

    def episode(env, trace, spec, record, raw, encoder, camera, scene, reference):
        number = record["episode"]
        assert record == selected[number]
        output = scope / f"episode_{number}"
        receipt = output/"verified.json"
        if receipt.exists():
            proof = read(receipt)
            assert proof["lock"] == identity and proof["raw_demo"] == record["raw_demo"]
            assert all(sha(output/name) == digest for name, digest in proof["sha256"].items())
            rows = read(output/"timesteps.json")
            with np.load(output/"features.npz", allow_pickle=False) as cached:
                fixed, aligned = cached["fixed"], cached["aligned"]
            print("Reusing verified clean features for episode", number, flush=True)
            return rows, fixed, aligned, proof["excluded"]
        rows, fixed, aligned, excluded = original(env, trace, spec, record, raw, encoder, camera, scene, reference)
        with TemporaryDirectory(dir=scope) as temporary:
            created = Path(temporary)
            write(created/"timesteps.json", rows)
            np.savez_compressed(created/"features.npz", fixed=np.asarray(fixed), aligned=np.asarray(aligned))
            write(created/"verified.json", dict(lock=identity, raw_demo=record["raw_demo"], excluded=excluded,
                  sha256={p.name: sha(p) for p in created.iterdir()}))
            os.rename(created, output)
        return rows, fixed, aligned, excluded

    with patch.object(early_visual, "RetryRangeFile", RecoverableRange), patch.object(extract, "episode", episode):
        extract.run(task)
    dest = extract.SAMPLES / f"task_{task}_GPU_{os.environ['SLURM_JOB_ID']}"
    write(dest/"transport_recovery.json", dict(lock=identity, episode_receipts=len(list(scope.glob("*/verified.json"))),
          range_bytes=WIDTH, wrapper_sha256=sha(Path(__file__)), scientific_extractor_sha256=sha(Path(extract.__file__)),
          optimizer_updates=0, plus_training_inputs=0))


if __name__ == "__main__":
    recover(int(sys.argv[1]))
