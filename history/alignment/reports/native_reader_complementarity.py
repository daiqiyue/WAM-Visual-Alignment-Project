"""Compare overlapping successes in already scored native-reader development policies."""

from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "wrist_localization": "v184_query_free_wrist_policy",
    "inference_attention": "v188_inference_grounded_policy",
    "motion_choice": "v191_motion_choice_policy",
}
CATEGORICAL = ("Light Conditions", "Background Textures", "Sensor Noise")
IDENTITY = ("task_index", "category", "suite", "perturbation", "init_state_id", "policy_seed", "protocol_sha256", "native")


def count(ids, table):
    success = {model:{key for key in ids if table[model][key]["candidate"]} for model in MODELS}
    mask = Counter("".join(str(int(key in outcomes)) for outcomes in success.values()) for key in ids)
    union = set.union(*success.values())
    return dict(cases=len(ids),individual={k:len(v) for k,v in success.items()},
                any_of_three=len(union),all_three=len(set.intersection(*success.values())),
                any_of_three_additional_over_wrist=sorted(union-success["wrist_localization"]),
                all_three_failed=sorted(ids-union),pattern_counts=dict(sorted(mask.items())))


def main():
    table, sources, protocol_hashes, native_checksums = {}, {}, set(), set()
    for name, folder in MODELS.items():
        file = ROOT/folder/"development"/"verified_paired_10k_clean20_plus120.json"
        content = file.read_bytes()
        r = json.loads(content)
        assert r["complete_protocol"] and len(r["rows"])==140
        table[name] = {x["case_id"]:x for x in r["rows"]}
        assert len(table[name])==140
        sources[str(file)] = hashlib.sha256(content).hexdigest()
        protocol_hashes.add(r["protocol"])
        native_checksums.add(r["checkpoints"]["native"])
    entries = table["wrist_localization"]
    assert len(protocol_hashes)==len(native_checksums)==1
    for model in MODELS:
        assert set(table[model])==set(entries)
        assert all(tuple(table[model][key][k] for k in IDENTITY)==tuple(row[k] for k in IDENTITY)
                   for key,row in entries.items())
    selectors = {"Clean": {k for k,r in entries.items() if r["suite"]=="clean"},
                 "Plus": {k for k,r in entries.items() if r["suite"]=="plus"}}
    selectors.update({group:{k for k,r in entries.items() if r["category"]==group} for group in CATEGORICAL})
    assert [len(selectors[k]) for k in ("Clean","Plus",*CATEGORICAL)]==[20,120,40,40,40]
    result = {k:count(ids,table) for k,ids in selectors.items()}
    output = ROOT/"reports"/"native_reader_complementarity.json"
    with output.open("x") as f:
        json.dump(dict(protocol=protocol_hashes.pop(),shared_native_checkpoint=native_checksums.pop(),
                       models=MODELS,sources=sources,model_order=list(MODELS),by_group=result,
                       interpretation="Outcome-aware union is retrospective coverage across fixed exposed cases; no policy uses it.",
                       new_rollouts=0,training_updates=0),f,indent=2)
        f.write("\n")
    for k,v in result.items():
        print(k,{x:y for x,y in v.items() if not isinstance(y,list)})


if __name__=="__main__":
    main()
