"""Estimate detectable reversals from fixed raw demonstrations and archived actions."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from v33.common import ROOT, now, sha, write
from v166_clean_object_motion_readout.probe import read
from v219_gripper_timing_audit import audit as previous

from . import filter as filtering


BASE = Path(__file__).resolve().parent


def inspect(actions):
    after = filtering.on_recording(actions)
    assert np.array_equal(actions[:, :6], after[:, :6])
    assert np.array_equal(actions[7::8, 6], after[7::8, 6])
    assert after[-1, 6] == actions[-1, 6]
    changed = np.flatnonzero(actions[:, 6] != after[:, 6])+1
    return dict(steps=len(actions), changed=len(changed), first_changed=(int(changed[0]) if len(changed) else None))


def self_test():
    def run(incoming, plan, expected):
        a = np.ones((len(plan),7), dtype=np.float32)
        a[:,6] = plan
        after = filtering.filter_chunk(a,incoming)
        assert np.array_equal(after[:,6],expected) and np.array_equal(after[:,:6],a[:,:6])

    run(None,[0,0,1,1,0,0,1,1],[0,0,0,0,0,0,1,1])
    run(0,[1,1,0,0,0,0,0,0],[0]*8)
    run(0,[0,0,1,1,1,1,0,0],[0,0,1,1,1,1,0,0])
    run(1,[1,0,1,0,0,1,0,1],[1]*8)
    run(1,[1,1,0],[1,1,0])
    run(None,[-1,-1,1,-1],[-1]*4)


def stat(rows):
    return dict(trajectories=len(rows),steps=sum(r["steps"] for r in rows),
                changed_trajectories=sum(r["changed"]>0 for r in rows), changed_steps=sum(r["changed"] for r in rows))


def run():
    self_test()
    manifest = read(previous.SPLIT)
    purity = read(previous.BASE / "audit.json")
    assert purity["original_clean_demonstrations_only"] and purity["training_updates"] == 0
    root = ROOT / "phase1/assets" / manifest["repo_id"] / "data/chunk-000"
    episodes = []
    for item in purity["episodes"]:
        idx = item["episode"]
        filename = root / f"episode_{idx:06d}.parquet"
        actions = np.asarray(pq.read_table(filename, columns=["action"])["action"].to_pylist())
        assert len(actions)==item["steps"]
        episodes.append(dict(episode=idx,split=item["split"],**inspect(actions)))
    archive = defaultdict(list)
    cases = read(previous.SCORES)
    assert cases["complete_protocol"] and len(cases["rows"]) == 140
    for pair in cases["rows"]:
        lengths = [pair[f"{side}_steps"] for side in ("native","candidate")]
        for side in ("native","candidate"):
            path = Path(pair[f"{side}_video"]).with_name("actions.npy")
            commands = np.load(path,allow_pickle=False)
            assert commands.shape == (pair[f"{side}_steps"],7)
            summary = inspect(commands[:min(lengths)])
            archive[side].append(dict(case_id=pair["case_id"],category=pair["category"],action_sha256=sha(path),**summary))
    clean = {split:stat([r for r in episodes if r["split"]==split]) for split in ("train","validation")}
    levels = sorted({row["category"] for row in cases["rows"]})
    stats = {side:{k:stat([r for r in rows if r["category"]==k]) for k in levels} for side,rows in archive.items()}
    result = dict(utc=now(),only_inference_preprocessing=True,scope="counterfactual command edit on original observation sequence",
                  length=filtering.MAX_PULSE,chunk=filtering.CHUNK,training_updates=0,scored_rollouts=0,
                  clean_demo_stats=clean, archived_command_stats=stats, episodes=episodes, archive=dict(archive),
                  sources={str(p):sha(p) for p in (Path(__file__),Path(filtering.__file__),previous.SPLIT,previous.SCORES,previous.BASE / "audit.json")})
    out = BASE / "archived_action_screen.json"
    assert not out.exists()
    write(out,result)
    print(clean)
    print(stats)


if __name__ == "__main__":
    run()
