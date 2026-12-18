"""Compare grasp error sources on the exact replayed cases."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(folder):
    rows=json.loads((folder/'verified.json').read_text())['rows']
    assert len(rows)==40
    groups={ 'Clean (10)': [r for r in rows if r['category']=='Clean'],
             'LIBERO-Plus development (30)': [r for r in rows if r['category']!='Clean']}
    legend=(('track_cm','Wrist tracking','#5266a8'),('geometry_cm','Warp relative to target','#6ca9a6'),
            ('perception_cm','Visual estimate to current target','#da9950'))
    figure, axes=plt.subplots(1,2,figsize=(9.2,4.2),sharey=True,layout='constrained')
    for ax,(phase,title) in zip(axes,(('trigger','Start of adjustment'),('contact','Donor grasp time')),strict=True):
        locations=np.arange(2)
        for i,(field,label,color) in enumerate(legend):
            values=[np.mean([np.linalg.norm(r['points'][phase][field]) for r in g]) for g in groups.values()]
            bars=ax.bar(locations+(i-1)*.24,values,.21,label=label,color=color)
            ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
        ax.set_title(title,loc='left')
        ax.set_xticks(locations,list(groups),fontsize=9)
        ax.set_ylim(0,1.24)
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='y',alpha=.22)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Mean component magnitude (cm)')
    figure.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
    figure.savefig(folder/'grasp_error_components.png',dpi=190)
    figure.savefig(folder/'grasp_error_components.pdf')


if __name__=='__main__':
    plot(Path(sys.argv[1]))
