"""Two matched settings, all forty cases, standalone English figures."""
from pathlib import Path
import numpy as np

ORDER=['moving_Memory','fixed_C0_Memory']
LABELS=['Moving clean target','Fixed C0 target']
GROUPS=['Clean','OOD','Light','Background','Sensor']


def plot(directory,rates,rows,cases,display):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5));colors=['#d99b3f','#4a8c9b']
    for axis,groups in zip(axes,[GROUPS[:2],GROUPS[2:]]):
        x=np.arange(len(groups));width=.3
        for i,(setting,label,color) in enumerate(zip(ORDER,LABELS,colors)):
            values=[100*next(r['rate'] for r in rates if r['setting']==setting and r['group']==g) for g in groups]
            bars=axis.bar(x+(i-.5)*width,values,width,color=color,label=label)
            for bar,value in zip(bars,values):axis.text(bar.get_x()+bar.get_width()/2,value+2,f'{value:.1f}%',ha='center',fontsize=10)
        axis.set_xticks(x,groups);axis.set_ylim(0,114);axis.set_ylabel('Success rate (%)');axis.spines[['top','right']].set_visible(False)
        axis.set_axisbelow(True);axis.grid(axis='y',alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
    fig.text(.5,.01,'Seed0, fixed5,000 updates; exposed development subset. Clean10 / OOD30; ten per category.',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.04,1,.91])
    for ext in ['png','pdf']:fig.savefig(directory/f'success_rates.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    fig,axis=plt.subplots(figsize=(8,15));matrix=np.array([[int(next(r['success'] for r in rows if r['setting']==s and r['case_id']==c['case_id'])) for s in ORDER] for c in cases])
    from matplotlib.colors import ListedColormap
    axis.imshow(matrix,aspect='auto',cmap=ListedColormap(['#ca7777','#609c80']),vmin=0,vmax=1)
    axis.set_xticks(range(2),LABELS);axis.xaxis.tick_top()
    names=[]
    inverse={v:k for k,v in display.items()}
    for i,case in enumerate(cases):
        names.append(f'T{case["task_index"]:02d} {inverse[case["category"]]}   {case["case_id"]}')
        for j in range(2):axis.text(j,i,'S' if matrix[i,j] else 'F',ha='center',va='center',color='white',fontsize=8)
    axis.set_yticks(range(40),names,fontsize=8);axis.set_title('All paired cases: S = success, F = failure',pad=22);fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(directory/f'all_case_outcomes.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)

