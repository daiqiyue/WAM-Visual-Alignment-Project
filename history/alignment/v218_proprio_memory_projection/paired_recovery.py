"""Recover the complete smoke archive and verify the same parameter names at both ends."""

from argparse import ArgumentParser
import hashlib
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from v33.common import now, sha, write
from v67_arps.utils import fingerprint
from v110_key_selected_evaluation.dispatch_ood import observe
from v121_adapter_interpolation import evaluation
from v121_adapter_interpolation.evaluate_gpu import fixture_current

from . import paired_coc as base
from .paired_coc_readback import verify


ROOT = base.BASE / "paired_recovery"
ORIGINAL_SMOKE = "7213032"


class WeightDigest:
    """Bind the exact parameter names before the inference freeze."""

    def __init__(self):
        self.names = None

    def __call__(self, model):
        values = dict(model.named_parameters())
        if self.names is None:
            self.names = tuple(name for name, p in values.items() if p.requires_grad)
            assert self.names
        h = hashlib.sha256()
        for name in self.names:
            h.update(name.encode())
            h.update(values[name].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()


def frozen():
    p = base.read(ROOT / "recovery_plan.json")
    assert p["original_plan_sha256"] == sha(base.PLAN)
    assert all(sha(f) == h for f, h in p["sources"].items())
    return p


def admit():
    assert observe(ORIGINAL_SMOKE) == ("FAILED", "1:0")
    plan = base.read(base.PLAN)
    source = base.BASE / f"PAIRED_{ORIGINAL_SMOKE}" / "progress.json"
    report = base.read(source)
    assert report["job"] == ORIGINAL_SMOKE and report["plan"] == plan["identity_sha256"]
    assert len(report["rows"]) == 15
    assert [(r["case"], r["arm"]) for r in report["rows"]] == [
        (c,arm) for c in plan["smoke_cases"] for arm in plan["arm_order"]]
    checked = sum(verify(row,plan) for row in report["rows"])
    for case in plan["smoke_cases"]:
        rows = [r for r in report["rows"] if r["case"] == case]
        assert all(r["state"] == rows[0]["state"] for r in rows)
    log = base.BASE / f"paired-coc-{ORIGINAL_SMOKE}.log"
    assert 'assert fingerprint(runtime.model) == point["fingerprint"]' in log.read_text()
    # Reproduce the original assertion and the repaired check on a live tensor.
    model = torch.nn.Linear(3, 2)
    check = WeightDigest()
    assert check(model) == fingerprint(model)
    expected = check(model)
    model.requires_grad_(False)
    assert fingerprint(model) == hashlib.sha256(b"").hexdigest()
    assert check(model) == expected
    with torch.no_grad():
        model.weight[0,0] += 1
    assert check(model) != expected
    out = ROOT / "recovery_plan.json"
    assert not out.exists()
    sources = (Path(__file__), base.BASE/"paired_coc_readback.py", ROOT/"RECOVERY_GPU.sbatch", ROOT/"SHARD_GPU.sbatch", source, log)
    write(out, dict(utc=now(),old_smoke=ORIGINAL_SMOKE,original_plan_sha256=sha(base.PLAN),
                    already_executed_rollouts=15,verified_complete_action_blocks=checked,
                    hypothesis="legacy fingerprint filters requires_grad flags",
                    same_case_replays=0,sources={str(f):sha(f) for f in sources}))
    print(out, checked, flush=True)


def recover():
    base.allocation(torch)
    p = frozen()
    plan = base.read(base.PLAN)
    job = os.environ["SLURM_JOB_ID"]
    out = ROOT / f"PAIRED_{job}"
    out.mkdir()
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    prior = base.probe.checked()
    point = prior["checkpoint"]
    assert point["receipt"]["sha256"] == plan["checkpoint"]
    runtime = base.runtime_source.restore(out/"runtime",base.runtime_source.checked())
    assert base.load(point["receipt"],runtime,base.read(prior["anchor_plan"]))["step"] == 10000
    bound = WeightDigest()
    expected = bound(runtime.model)
    assert expected == fingerprint(runtime.model) == point["fingerprint"]
    runtime.model.eval().requires_grad_(False)
    assert fingerprint(runtime.model)==hashlib.sha256(b"").hexdigest()
    assert bound(runtime.model)==expected
    manifest, _ = evaluation.checked()
    projector = base.project.load(plan["fit_path"],"cuda")
    signatures={}
    for cid,fixture in manifest["fixtures"].items():
        obs=fixture_current(fixture)
        runtime.reference_cache.clear()
        native=runtime.predict_action(obs,7)
        with patch.object(runtime,"memories",base.project.Readout(runtime,projector)):
            corrected=runtime.predict_action(obs,7)
        assert np.array_equal(runtime.predict_action(obs,7),native)
        signatures[cid]=dict(native=base.array_hash(native),projection=base.array_hash(corrected))
    assert bound(runtime.model)==expected and all(not t.requires_grad for t in runtime.model.parameters())
    original=base.read(base.BASE/f"PAIRED_{ORIGINAL_SMOKE}"/"progress.json")
    assert sum(verify(row,plan) for row in original["rows"])==p["verified_complete_action_blocks"]
    recovered=dict(original,job=job,recovered_from_rollout_job=ORIGINAL_SMOKE,
                   original_job_remains_failed=True,parameter_guard_code_reproduced=True,
                   later_same_device_inference_weight_digest=expected,tracked_parameters=len(bound.names),
                   recovery_action_signatures=signatures,new_rollouts_in_recovery=0,shared_writes=0)
    write(out/"completed.json",recovered)


def score(shard):
    frozen()
    ticket = (ROOT/"paired_coc_smoke_job.txt").read_text().strip()
    assert observe(ticket)==("COMPLETED","0:0")
    proof=base.read(ROOT/f"PAIRED_{ticket}"/"completed.json")
    assert proof["recovered_from_rollout_job"]==ORIGINAL_SMOKE and proof["original_job_remains_failed"]
    assert proof["later_same_device_inference_weight_digest"] and proof["new_rollouts_in_recovery"]==0
    # The original inputs, scoring function and immutable case plan are reused.
    with patch.multiple(base,BASE=ROOT,fingerprint=WeightDigest()):
        base.run(shard)


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--admit",action="store_true")
    group.add_argument("--recover",action="store_true")
    group.add_argument("--shard",type=int,choices=range(7))
    args=cli.parse_args()
    if args.admit:
        admit()
    elif args.recover:
        recover()
    else:
        score(args.shard)
