"""Pair only independently accepted full-map trials on the common case IDs."""
from collections import Counter

from v33.common import now, sha, write
from v110_key_selected_evaluation.dispatch_ood import observe
from v227_clean_metric_geometry.depth import read
from v300_soft_stereo_closed_loop.evaluate import ARMS, OUT, REGISTRY, hard

IDENTITY = ("case_id","suite","category","task_index","init_state_id","policy_seed","protocol_sha256","checkpoint_sha256")


def run():
    reg = read(REGISTRY)
    dispatch = read(OUT/"dispatch.json")
    assert dispatch["registry"] == reg["identity_sha256"]
    manifest, protocol = hard.reference.checked()
    source = hard.pairing.ANCHOR
    anchor = read(source)
    assert anchor["protocol"] == reg["protocol"] == protocol["identity_sha256"]
    native = {r["case_id"]:r for r in anchor["rows"]}
    assert list(native) == manifest["case_ids"]
    scores, sources = {}, {str(source):sha(source),str(REGISTRY):sha(REGISTRY)}
    for arm in ARMS:
        folder = OUT/arm
        plan = read(folder/"plan.json")
        assert anchor["checkpoints"]["candidate"] == plan["point"]["receipt"]["sha256"]
        scores[arm] = {}
        for shard in range(7):
            path = folder/f"verified_shard{shard}.json"
            if not path.is_file():
                continue
            p = read(path)
            assert observe(p["job"]) == ("COMPLETED","0:0")
            assert p["job"] == dispatch["arms"][arm]["jobs"][str(shard)]
            assert p["eval_plan_sha256"] == plan["identity_sha256"]
            assert [r["case_id"] for r in p["rows"]] == manifest["case_ids"][shard*20:shard*20+20]
            for row in p["rows"]:
                assert row["arm"] == arm and row["protocol_sha256"] == plan["protocol"]
                assert row["checkpoint_sha256"] == plan["point"]["receipt"]["sha256"]
                assert row["case_id"] not in scores[arm]
                scores[arm][row["case_id"]] = row
            sources[str(path)] = sha(path)
    rows = []
    for cid in manifest["case_ids"]:
        if any(cid not in scores[arm] for arm in ARMS):
            continue
        correct, misplaced = (scores[a][cid] for a in ARMS)
        old = native[cid]
        assert all(correct[k] == misplaced[k] for k in IDENTITY)
        assert all(correct[k] == old[k] for k in IDENTITY if k != "checkpoint_sha256")
        rows.append(dict({k:correct[k] for k in IDENTITY},correct=correct["success"],
                         misplaced=misplaced["success"],native=old["candidate"]))
    metrics = {}
    for tag in ("Clean","OOD","Light Conditions","Background Textures","Sensor Noise"):
        subset = [r for r in rows if r["category"]==tag or (tag=="OOD" and r["suite"]=="plus")]
        if not subset:
            continue
        stats = Counter((r["misplaced"],r["correct"]) for r in subset)
        metrics[tag] = dict(n=len(subset), correct=sum(r["correct"] for r in subset),
                            misplaced=sum(r["misplaced"] for r in subset), native=sum(r["native"] for r in subset),
                            correct_gains=stats[0,1],correct_regressions=stats[1,0])
    path = OUT/f"verified_same_cases_{len(rows):03}.json"
    if path.is_file():
        before = read(path)
        assert before["rows"] == rows and before["metrics"] == metrics
    else:
        write(path,dict(utc=now(), protocol=reg["protocol"], development_only=True,
                        incomplete=len(rows)!=140, available_per_arm={a:len(v) for a,v in scores.items()},
                        metrics=metrics, rows=rows, sources=sources))
    print(path,metrics,flush=True)


if __name__ == "__main__":
    run()
