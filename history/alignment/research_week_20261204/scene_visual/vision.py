import numpy as np
from research_week_20261204.local_grasp_likelihood.geometry import project,sample_grid,predict

def features(grid,pose,cameras,points):
    channels=[]
    for i,name in enumerate(('external','wrist')):
        uv,seen=project(points,pose,cameras,name)
        channels.append(sample_grid(grid[i],uv,seen))
    return np.column_stack(channels)

def estimate(grid,pose,cameras,model,arm):
    result=[]
    for item in model:
        if arm=='mean' or item['fixed']:
            result.append(item['mean'])
        else:
            points=np.asarray(item['points']);x=features(grid,pose,cameras,points)
            result.append(predict(x,np.asarray(item['prior']),item[arm])@points)
    return np.array(result)
