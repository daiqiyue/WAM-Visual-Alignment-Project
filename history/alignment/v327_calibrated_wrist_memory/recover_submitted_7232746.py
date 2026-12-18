"""Resume the fixed evaluation after a proven zero-action renderer veto."""

from argparse import ArgumentParser
import fcntl
import os
from pathlib import Path
from time import sleep
from unittest.mock import patch

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe, submit
from v227_clean_metric_geometry.depth import read
from v294_stereo_action_reader import development
from v297_renderer_recovery.run import NODES, zero_action_veto
from v300_soft_stereo_closed_loop.evaluate import qualified_nodes

from . import closed_loop, raw_control


def recover():
    runner = development.runner
    directory = development.OUT
    dispatch_file = directory / "dispatch.json"
    with (directory / "dispatch.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = read(dispatch_file)
        previous_job = state["cpu_job"]
        assert observe(previous_job)[0] not in development.reference.LIVE
        assert state["status"] != "all_fixed_trials_independently_verified"
        plan, protocol = runner.checked()
        clean = read(runner.proof(0))
        assert observe(clean["job"]) == ("COMPLETED", "0:0")
        assert clean["eval_plan_sha256"] == plan["identity_sha256"]
        assert len(clean["rows"]) == 20
        assert sum(row["success"] for row in clean["rows"]) >= plan["clean_minimum"]
        prior = directory / f"dispatch_before_recovery_{previous_job}.json"
        if not prior.exists():
            write(prior, state)
        history = state.setdefault("zero_action_renderer_attempts", {})
        qualified = qualified_nodes(plan["protocol"])
        preference = (NODES[0], "compute-node")
        assert set(preference) <= set(qualified)

        def commit(status):
            state.update(utc=now(), cpu_job=os.environ["SLURM_JOB_ID"], status=status,
                         recovered_dispatch={str(prior): sha(prior)})
            write(dispatch_file, state)

        while True:
            for shard in range(1, 7):
                key = str(shard)
                if runner.proof(shard).exists():
                    continue
                job = state["jobs"].get(key)
                if job is not None:
                    slurm = observe(job)
                    if slurm == ("COMPLETED", "0:0"):
                        runner.audit(shard, job, plan, protocol)
                        commit("audited")
                        continue
                    if slurm[0] in development.reference.LIVE:
                        continue
                    receipt = zero_action_veto(shard, job, plan, protocol)
                    history.setdefault(key, []).append(receipt)
                    del state["jobs"][key]
                    commit("verified_zero_action_renderer_veto")
                used = {entry["node"] for entry in history.get(key, [])}
                ordered = (preference[shard % 2], preference[1 - shard % 2], *qualified)
                node = next((candidate for candidate in ordered if candidate not in used), None)
                assert node is not None, (shard, used)
                new = submit(["--time-min=00:35:00", f"--nodelist={node}",
                              str(Path(development.BASE) / "DEVELOPMENT_GPU.sbatch"), key])
                if new is not None:
                    state["jobs"][key] = new
                    commit("submitted_replacement")
            if all(runner.proof(shard).exists() for shard in range(7)):
                break
            sleep(25)

        with patch.multiple(development.pairing, OUT=directory, ASSETS=development.ASSETS,
                            ARM=development.ARM):
            development.pairing.summarize(plan)
        commit("all_fixed_trials_independently_verified")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=("calibrated", "raw"))
    entry = {"calibrated": closed_loop, "raw": raw_control}[cli.parse_args().arm]
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    with patch.object(development, "dispatch", recover):
        entry.execute(None)
