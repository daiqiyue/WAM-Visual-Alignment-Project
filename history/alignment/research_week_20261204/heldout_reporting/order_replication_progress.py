"""Count written replica receipts without reading success labels."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
LOCK = HERE/'order_replication_lock.json'
RUNS = HERE/'order_replication_runs'


def progress():
    content = LOCK.read_bytes()
    design = json.loads(content)
    identity = sha256(content).hexdigest()
    planned = design['cases'].keys()
    orders = {}
    for order in design['checkpoints']:
        root = RUNS/f'order_{order}'
        observed = Counter()
        errors = set()
        scopes = set()
        for run in root.glob('GPU_*'):
            for candidate in run.iterdir():
                case = candidate.name
                if case not in planned:
                    continue
                for arm in ('native','router'):
                    directory = candidate/'native' if arm=='native' else candidate/'router'/'router'
                    if (directory/'verified.json').is_file():
                        observed[case,arm] += 1
                if (candidate/'infrastructure_error.json').is_file():
                    errors.add(case)
            completion = run/'completed.json'
            if completion.is_file():
                data = json.loads(completion.read_bytes())
                assert data['lock']==identity and data['order']==order
                if not data['failures'] and set(data['completed'])==set(design['shards'][data['scope']]):
                    scopes.add(data['scope'])
        matched = {case for case in planned if observed[case,'native']==observed[case,'router']==1}
        orders[order] = dict(written_receipts=sum(observed.values()), complete_case_pairs=len(matched),
                             planned_receipts=2*len(planned), qualified_scopes=sorted(scopes),
                             duplicate_receipts=sum(n>1 for n in observed.values()),
                             unresolved_infrastructure_cases=sorted(errors-matched))
    print(json.dumps(dict(lock=identity,orders=orders,planned_new_rollouts=design['score_budget']),indent=2))


if __name__=='__main__':
    progress()
