"""Plot the four fully audited fixed1000 development policies."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'alignment/v13'


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    summary=json.loads((BASE/'matched_comparison/summary.json').read_text())
    assert summary['status']=='completed_four_policy_matched_development_audit' and summary['unique_model_case_trials']==120
    order=['augmentation_only','memory_consistency','action_readout_consistency','calibrated_readout']
    labels=['Augmentation\nonly','Video-memory\nconsistency','Action-readout\nconsistency','Calibrated\nreadout']
    storage=json.loads((ROOT/'alignment/v6/storage.json').read_text())
    assets=Path(storage['assets_root'])/'figures/v13_calibrated_training1000'
    assert not (assets/'success_rates.png').exists()
    figure,axis=plt.subplots(figsize=(8,4.6),constrained_layout=True)
    x=np.arange(4);width=.34
    for offset,group,color in [(-width/2,'Clean','#2563eb'),(width/2,'OOD','#e29a34')]:
        values=[100*next(r['rate'] for r in summary['summary'] if r['model']==m and r['group']==group) for m in order]
        bars=axis.bar(x+offset,values,width,color=color,label=group)
        axis.bar_label(bars,labels=[f'{v:.0f}%' for v in values],padding=3,fontsize=10)
    axis.set_xticks(x,labels);axis.set(ylim=(0,110),yticks=[0,25,50,75,100],ylabel='Task success (%)',title='Fixed 1,000-update development comparison')
    axis.spines[['top','right']].set_visible(False);axis.grid(axis='y',alpha=.2);axis.set_axisbelow(True)
    axis.legend(loc='upper left',bbox_to_anchor=(0,1.01),ncol=2,frameon=False)
    figure.supxlabel('Seed 0 • 10 clean + 20 exposed OOD cases per policy • not full LIBERO-Plus',fontsize=9)
    for suffix in ['png','pdf']:figure.savefig(assets/('success_rates.'+suffix),dpi=170)
    plt.close(figure)
    print(str(assets/'success_rates.png'))


if __name__=='__main__':main()
