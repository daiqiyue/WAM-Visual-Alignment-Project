"""Audit matched completed shards and compare them with the common 10k anchor."""

from pathlib import Path

from v33.common import now, sha, write
from v94_parallel_predictive_evaluation.full_results.audit import cluster_interval
from v94_parallel_predictive_evaluation.result_audit.audit import paired
from v166_clean_object_motion_readout.probe import slurm_done
from v227_clean_metric_geometry.depth import read
from v331_current_spatial_edges.evaluate import BY_CATEGORY, IDENTITY, REFERENCE
from v343_spatial_early_recovery.evaluate import ARMS, OUT


ANCHOR = OUT.parents[1] / "v184_query_free_wrist_policy/development/verified_paired_10k_clean20_plus120.json"


def main():
    manifest, protocol = REFERENCE.checked()
    registry = read(OUT / "registry.json")
    assert registry["protocol"] == protocol["identity_sha256"]
    old = read(ANCHOR)
    assert old["complete_protocol"] and old["protocol"] == registry["protocol"]
    assert [r["case_id"] for r in old["rows"]] == manifest["case_ids"]
    archive = {r["case_id"]: dict(r, arm="common_10k", success=r["candidate"]) for r in old["rows"]}
    plans = {arm: read(registry["arms"][arm]["path"]) for arm in ARMS}
    assert all(plan["cases"] == manifest["case_ids"] for plan in plans.values())
    sources = {str(ANCHOR): sha(ANCHOR)}
    complete = {arm: [] for arm in ARMS}
    for arm in ARMS:
        for shard in range(7):
            path = OUT / arm / f"verified_shard{shard}.json"
            if path.exists():
                complete[arm].append(shard)
    matched = sorted(set.intersection(*(set(indices) for indices in complete.values())))
    data = {arm: [] for arm in (*ARMS, "common_10k")}
    for shard in matched:
        cohort = {}
        for arm in ARMS:
            path = OUT / arm / f"verified_shard{shard}.json"
            proof = read(path)
            slurm_done(proof["job"])
            plan = plans[arm]
            assert proof["eval_plan_sha256"] == plan["identity_sha256"]
            rows = proof["rows"]
            assert [r["case_id"] for r in rows] == plan["cases"][20 * shard:20 * (shard + 1)]
            assert all(r["arm"] == arm and r["checkpoint_sha256"] == plan["point"]["receipt"]["sha256"] for r in rows)
            cohort[arm] = rows
            sources[str(path)] = sha(path)
        cohort["common_10k"] = [archive[r["case_id"]] for r in cohort[ARMS[0]]]
        assert all(a[k] == b[k] == c[k] for a, b, c in zip(*cohort.values(), strict=True) for k in IDENTITY)
        for arm, rows in cohort.items():
            data[arm].extend(rows)
    metrics = {}
    for category, total in BY_CATEGORY.items():
        rows = {arm: [r for r in values if r["category"] == category or (category == "OOD" and r["suite"] == "plus")]
                for arm, values in data.items()}
        count = len(rows[ARMS[0]])
        assert count <= total and all(len(values) == count for values in rows.values())
        if count:
            scores = {arm: sum(r["success"] for r in values) for arm, values in rows.items()}
            comparisons = {}
            for ref in (ARMS[1], "common_10k"):
                pair = rows[ref] + rows[ARMS[0]]
                comparisons[ref] = paired(pair, ref, ARMS[0])
                if count == total:
                    comparisons[ref]["task_cluster_95pp"] = cluster_interval(pair, ref, ARMS[0])
            metrics[category] = dict(matched_cases=count, planned_cases=total, successes=scores, paired=comparisons)
    item = dict(utc=now(), verified_shards=complete, shared_verified_shards=matched,
                complete_development=matched == list(range(7)), single_seed=True, sources=sources, metrics=metrics)
    write(OUT / "independent_progress.json", item)
    for name, totals in metrics.items():
        print(name, totals["matched_cases"], "/", totals["planned_cases"], totals["successes"], flush=True)


if __name__ == "__main__":
    main()
