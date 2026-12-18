"""Verify the two 15k endpoints on identical cases, using only scored rollouts."""

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v166_clean_object_motion_readout.probe import slurm_done

from .development import LABELS
from .production import ARMS, BASE, OUT, checked, endpoints, read


def run():
    lock = checked()
    train = endpoints()
    submission = read(OUT/"submission.json")
    destination = BASE/"development"
    rows, sources = {}, {}
    checkpoint = {}
    for arm in ARMS:
        slurm_done(submission["evaluators"][arm])
        folder = destination/arm
        archived = read(folder/"dispatch.json")
        assert archived["status"] == "both_fixed_endpoints_independently_verified"
        assert set(archived["jobs"])==set(map(str,range(7)))
        found = read(train[arm])
        cp = found["point"]["receipt"]["sha256"]
        checkpoint[arm] = cp
        selected = []
        for shard in range(7):
            p = folder/f"verified_shard{shard}.json"
            verified = read(p)
            slurm_done(str(archived["jobs"][str(shard)]))
            assert str(verified["job"])==str(archived["jobs"][str(shard)]) and len(verified["rows"])==20
            assert all(row["arm"]==LABELS[arm] and row["checkpoint_sha256"]==cp and
                       row["protocol_sha256"]==lock["protocol"] for row in verified["rows"])
            selected += verified["rows"]
            sources[str(p)] = sha(p)
        assert [r["case_id"] for r in selected]==lock["cases"]
        rows[arm] = selected
    pairs = list(zip(*(rows[a] for a in ARMS),strict=True))
    x,y = (LABELS[a] for a in ARMS)
    parent = read(lock["parent_readback"])
    assert parent["complete_protocol"] and parent["protocol"]==lock["protocol"]
    assert parent["checkpoints"]["candidate"]==lock["parent_10k"]
    old = {r["case_id"]:r for r in parent["rows"]}
    assert set(old)==set(lock["cases"])
    sources[lock["parent_readback"]] = sha(lock["parent_readback"])

    def compare(matches,reference,candidate):
        result = {}
        for name in ("Clean","OOD","Light Conditions","Background Textures","Sensor Noise"):
            found = [r for a,b in matches if a["category"]==name or (name=="OOD" and a["suite"]=="plus") for r in (a,b)]
            result[name] = dict(**paired(found,reference,candidate),
                successes={r:sum(w["success"] for w in found if w["arm"]==r) for r in (reference,candidate)},
                task_cluster_95pp=cluster_interval(found,reference,candidate))
        return result

    archive = "v184_parent_10k"
    vs_parent = {}
    for arm, chain in rows.items():
        anchor_pairs = []
        for candidate in chain:
            earlier = old[candidate["case_id"]]
            assert all(candidate[k]==earlier[k] for k in ("task_index","suite","category"))
            anchor = dict(earlier,arm=archive,success=earlier["candidate"])
            anchor_pairs.append((anchor,candidate))
        vs_parent[arm] = compare(anchor_pairs,archive,LABELS[arm])
    result = compare(pairs,x,y)
    assert 2*len(lock["cases"])==sum(map(len,rows.values()))
    output = destination/"matched_15000_verified.json"
    assert not output.exists()
    write(output,dict(utc=now(),protocol=lock["protocol"],training_plan=lock["identity_sha256"],
                      old_development_cases=True,training_data_original_clean_only=True,
                      checkpoints={**checkpoint,archive:lock["parent_10k"]},metrics=result,
                      versus_unchanged_parent=vs_parent,rows=rows,source_sha256=sources))
    print(result,flush=True)


if __name__=="__main__":
    run()
