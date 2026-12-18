"""Minimal CPU reproduction of the independent toy optimizer gate, no model data."""
import json
from pathlib import Path
import platform
import numpy as np
import scipy
from scipy.optimize import minimize
from .solver import solve


def main():
    w=np.array([[1.,0.,0.],[0.,1.,0.]])
    b=np.array([.1,-.2])
    y=np.array([[.2,.1],[5.,4.]])
    oracle=solve(w,b,y)
    rows=[]
    for i,target in enumerate(y):
        objective=lambda z:np.mean((w@z+b-target)**2)
        gradient=lambda z:w.T@(w@z+b-target)
        for analytic in [False,True]:
            equality=dict(type='eq',fun=lambda z:z.sum())
            inequality=dict(type='ineq',fun=lambda z:3.-z@z)
            if analytic:
                equality['jac']=lambda z:np.ones(3)
                inequality['jac']=lambda z:-2*z
            result=minimize(objective,np.zeros(3),method='SLSQP',jac=gradient if analytic else None,
                constraints=[equality,inequality],options=dict(ftol=1e-12,maxiter=1000))
            z=result.x;g=gradient(z);g-=g.mean()
            multiplier=max(0.,-float(g@z)/(2*float(z@z))) if z@z>1e-12 else 0.
            rows.append(dict(target=target.tolist(),analytic_derivatives=analytic,
                success=bool(result.success),status=int(result.status),message=result.message,
                function=float(result.fun),spectral_floor=float(oracle['floor'][i]),
                difference=float(result.fun-oracle['floor'][i]),z=z.tolist(),
                sum_constraint=float(z.sum()),norm2=float(z@z),
                independently_estimated_norm_multiplier=multiplier,
                KKT_tangent_residual=float(np.linalg.norm(g+2*multiplier*z))))
    result=dict(platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,rows=rows,
                model_data_loaded=False,optimizer_updates=0)
    path=Path(__file__).resolve().parent/'CPU_numeric_reproduction.json'
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
