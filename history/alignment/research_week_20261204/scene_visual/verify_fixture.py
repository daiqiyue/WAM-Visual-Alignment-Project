import json
from pathlib import Path
from collections import defaultdict
from hashlib import sha256

HERE=Path(__file__).resolve().parent
def run():
    d=HERE/'fixture_7558250';groups=defaultdict(list)
    for t in (0,3):
        assert (d/f'task_{t}'/'cases.csv').is_file()
        for line in (d/f'task_{t}'/'reset.jsonl').read_text().splitlines():
            r=json.loads(line);groups[t,r['episode']].append(r)
    assert len(groups)==4
    for g in groups.values():
        assert [r['arm'] for r in g]==['mean','repeat_mean']
        assert all(g[0][k]==g[1][k] for k in ('start_hashes','commands','source','executed','success'))
    inputs=[p for p in d.glob('task_*/reset.jsonl')]+[HERE/'stable_validate.py',HERE/'validation_parity/protocol.md']
    obj=dict(cases=len(groups),all_start_states_and_commands_identical=True,sha256={str(p):sha256(p.read_bytes()).hexdigest() for p in inputs})
    (d/'verified.json').write_text(json.dumps(obj,indent=2))
if __name__=='__main__':run()
