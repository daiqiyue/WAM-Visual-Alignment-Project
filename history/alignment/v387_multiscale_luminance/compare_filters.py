"""Compare audited camera filters on identical actually completed cases."""

from argparse import ArgumentParser
import json
from pathlib import Path

from v33.common import now,sha,write
from v381_matched_reader_bands.compare import paired


def run(inputs,output):
    input_proofs={p:json.loads(p.read_text()) for p in inputs}
    names={proof["candidate"] for proof in input_proofs.values()}
    assert len(names)==len(inputs) and all(p["scope"]=="fixed exposed development cases" for p in input_proofs.values())
    assert all(p["source_native"]==next(iter(input_proofs.values()))["source_native"] for p in input_proofs.values())
    registry,metadata,rows={},{},{}
    for proof in input_proofs.values():
        arm=proof["candidate"]
        rows[arm]={r["case"]:r for r in proof["rows"]}
        assert len(rows[arm])==proof["actual"]
        for case,r in rows[arm].items():
            assert registry.setdefault(case,r["reference_success"])==r["reference_success"]
            desc=dict(task=r["task"],category=r["category"])
            assert metadata.setdefault(case,desc)==desc
    common=set.intersection(*(set(x) for x in rows.values()))
    selected={arm:{case:records[case]["success"] for case in common} for arm,records in rows.items()}
    comparisons={arm:paired(registry,index,metadata) for arm,index in selected.items()}
    history={}
    for arm,data in rows.items():
        verified=sorted(set(data)&common)
        changed=[case for case in verified if data[case]["edited_blocks"]]
        history[arm]=dict(available_cases=len(data),common_cases=len(verified),
                          common_edited={cat:sum(metadata[k]["category"]==cat for k in changed)
                                         for cat in sorted({metadata[k]["category"] for k in verified})})
    result=dict(utc=now(),scope="same actually completed case IDs; all exposed development",
                complete=len(common)==140 and all(x["complete"] for x in input_proofs.values()),
                common_cases=len(common),availability=history,comparisons= comparisons,
                sources={str(p):sha(p) for p in inputs})
    assert not output.exists();write(output,result)
    print({k:{c:(v["candidate_success"],v["reference_success"],v["cases"]) for c,v in t.items()}
          for k,t in result["comparisons"].items()},flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__);cli.add_argument("output",type=Path);cli.add_argument("input",type=Path,nargs="+")
    a=cli.parse_args();run(a.input,a.output)
