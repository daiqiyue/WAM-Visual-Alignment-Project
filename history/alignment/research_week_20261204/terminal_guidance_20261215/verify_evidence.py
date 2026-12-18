from reproduce import audit,checkrows
import vectors,failure_cases,contraction,shadow,hashlib,json
from reproduce import rows,F
if __name__=='__main__':
    out=audit()
    for k,r in zip(['vectors.csv','decomposition.csv','paired_events.csv','failure_summary.csv'],[*vectors.compute(),*failure_cases.compute()]):checkrows(r,k)
    for k,r in zip(['gate_cases.csv','gate_summary.csv','shadow.csv','shadow_summary.csv'],[*contraction.compute(),*shadow.compute()]):checkrows(r,k)
    h=hashlib.sha256(json.dumps(rows('counts.csv'),sort_keys=True).encode()).hexdigest()
    assert h in (F/'log-7768100.txt').read_text()
    print('PASS contraction and history requests, independent stream tally')
    print('PASS including squared distance identity and flip accounting',out)
