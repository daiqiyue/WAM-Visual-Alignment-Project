"""Compare the required late porcelain correction to raw clean label support."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def stats(rows):
    xy=np.linalg.norm(np.asarray(rows)[:,:2],axis=1)
    return dict(n=len(rows),median_xy_cm=float(100*np.median(xy)),
                p90_xy_cm=float(100*np.quantile(xy,.9)),max_xy_cm=float(100*xy.max()))


def run(labels):
    report=read(labels/'verified.json')
    groups=defaultdict(list)
    m=read(HERE/'bank_7574216/medians.json')
    for t in range(10):
        path=labels/f'task_{t}/labels.json'
        for r in read(path)['rows']:
            g='/'.join(r['goal'])
            target=np.asarray(m[str(t)][g]['median_xyz'])
            delta=target-np.asarray(r['xyz'])+r['receiver']
            groups[f'{t}/{g}/lead{r["lead"]}'].append(delta)
    critical='0/on/porcelain_mug_1/plate_1'
    target=read(HERE/'readout_7574477/verified.json')
    case=next(r for r in target['records'] if r['case']=='clean_t04_i07')
    y=np.linalg.norm(case['truth_correction_cm'][:2])
    results={k:stats(v) for k,v in sorted(groups.items())}
    j=dict(label_events=report['events'],critical_role=critical,benchmark_preopen_xy_error_cm=float(y),
           critical_support={k:v for k,v in results.items() if k.startswith(critical)},
           all_groups=results)
    (labels/'support_comparison.json').write_text(json.dumps(j,indent=2)+'\n')
    print(j['critical_support'],j['benchmark_preopen_xy_error_cm'],flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
