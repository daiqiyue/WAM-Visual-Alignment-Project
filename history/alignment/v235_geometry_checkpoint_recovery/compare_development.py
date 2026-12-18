"""Pair independently accepted prefixes against the identical v184 and native-15k cases."""

from collections import Counter
from pathlib import Path

from v33.common import ROOT, now, sha, write
from v224_pose_surface_prior.paired_progress import ANCHOR, IDENTITY, NATIVE, load_proofs, read


ALIGNMENT = ROOT / "alignment"
BRANCHES = {
    "depth": "v229_wrist_depth_policy",
    "height": "v232_wrist_height_policy",
    "surface_position": "v237_grip_relative_surface",
    "surface_orientation": "v242_grip_surface_orientation",
}


def scope(rows):
    def scores(subset, ref):
        change = Counter((row[ref], row["candidate"]) for row in subset)
        return dict(cases=len(subset), candidate=sum(row["candidate"] for row in subset),
                    baseline=sum(row[ref] for row in subset),
                    gains=change[0,1], regressions=change[1,0])

    return {k: {ref: scores(subset,ref) for ref in ("native_15k","v184_10k")}
            for k in ("Clean","plus","Light Conditions","Background Textures","Sensor Noise")
            if (subset := [row for row in rows if k in (row["category"],row["suite"])])}


def guard(record):
    proof = Path(record["metadata"]).with_name("canonical_start_guard.json")
    data = read(proof)
    assert data["passed"]
    return data["actual"]


def run():
    orig = read(ANCHOR)
    assert orig["complete_protocol"]
    native, native_plan, sources = load_proofs(NATIVE)
    assert len(native) == 140 and native_plan["protocol"] == orig["protocol"]
    order = [row["case_id"] for row in orig["rows"]]
    sources[str(ANCHOR)] = sha(ANCHOR)
    reports = {}
    for branch, folder in BRANCHES.items():
        path = ALIGNMENT/folder/"development"
        if not all((path/name).exists() for name in ("plan.json","dispatch.json")):
            continue
        results, plan, accepted = load_proofs(path)
        assert plan["protocol"] == orig["protocol"] and plan["cases"] == order
        assert set(results) == set(order[:len(results)])
        if not results:
            continue
        sources.update(accepted)
        rows = []
        for reference in orig["rows"][:len(results)]:
            key = reference["case_id"]
            a, b = results[key], native[key]
            assert all(a[k] == b[k] == reference[k] for k in (*IDENTITY,"perturbation"))
            assert guard(a) == guard(b)
            rows.append(dict({k: reference[k] for k in (*IDENTITY,"perturbation")},
                             candidate=a["success"], native_15k=b["success"], v184_10k=reference["candidate"],
                             candidate_steps=a["steps"], metadata=a["metadata"]))
        reports[branch] = dict(trials=len(rows), checkpoint=plan["point"]["receipt"]["sha256"],
                               metrics=scope(rows), rows=rows)
    if not reports:
        print("No completed geometry rollout shard.")
        return
    suffix = "_".join(str(reports.get(k,{}).get("trials",0)) for k in BRANCHES)
    file = ALIGNMENT/"reports"/f"native_geometry_prefix_{suffix}_20261121.json"
    if not file.exists():
        write(file, dict(utc=now(), scope="only completed audited shards; exposed fixed development cases",
                         protocol=orig["protocol"], branches=reports, sources=sources))
    print(file, {k:r["metrics"] for k,r in reports.items()}, flush=True)


if __name__ == "__main__":
    run()
