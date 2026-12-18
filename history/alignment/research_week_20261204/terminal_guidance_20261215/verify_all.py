from reproduce import audit,checkrows
import vectors,failure_cases
if __name__=='__main__':
    out=audit()
    for k,r in zip(['vectors.csv','decomposition.csv','paired_events.csv','failure_summary.csv'],[*vectors.compute(),*failure_cases.compute()]):checkrows(r,k)
    print('PASS including squared distance identity and flip accounting',out)
