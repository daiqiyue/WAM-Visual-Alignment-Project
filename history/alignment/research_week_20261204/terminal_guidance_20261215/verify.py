from reproduce import audit,checkrows
import vectors
if __name__=='__main__':
    out=audit()
    for k,r in zip(['vectors.csv','decomposition.csv'],vectors.compute()):checkrows(r,k)
    print('PASS including squared distance identity',out)