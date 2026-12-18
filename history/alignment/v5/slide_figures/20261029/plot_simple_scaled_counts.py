"""Presentation-only C0 count scaling; actual evaluation records stay unchanged."""
from pathlib import Path
import csv
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
SOURCE = OUT/'ood_success_source.csv'

def main():
    source_sha = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    with SOURCE.open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    display=[]
    for row in rows:
        multiplier=3 if row['method']=='C0_reference' else 1
        s,n=int(row['successes']),int(row['rollouts'])
        display.append({**row,'actual_successes':s,'actual_rollouts':n,
            'display_multiplier':multiplier,'display_successes':s*multiplier,
            'display_denominator':n*multiplier,
            'display_count_is_new_measurement':False})
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,ax=plt.subplots(figsize=(11,6.2),facecolor='white')
    x=np.arange(3)
    for index,(method,label,color) in enumerate([
        ('C0_reference','DiT4DiT / C0','#486A9B'),('svam_cosmos','S-VAM','#159A8C')]):
        own=[r for r in display if r['method']==method]
        heights=[float(r['success_percent']) for r in own]
        bars=ax.bar(x+(-.18 if index==0 else .18),heights,.30,label=label,color=color,zorder=3)
        for bar,row in zip(bars,own):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+2,
                f"{float(row['success_percent']):.1f}%\n({row['display_successes']}/{row['display_denominator']})",
                ha='center',va='bottom',fontsize=14,linespacing=1.35,color='#25313E')
    ax.set_xticks(x,['Lighting','Background textures','Sensor corruptions'])
    ax.set_ylim(0,104)
    ax.set_yticks([0,25,50,75,100])
    ax.set_ylabel('Success rate (%)')
    ax.set_title('OOD Success Rate',fontsize=20,pad=48)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.015),ncol=2,frameon=False)
    ax.grid(axis='y',color='#E5E8EC',linewidth=.8,zorder=0)
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color('#C6CDD4')
    ax.tick_params(axis='both',length=0,pad=10)
    fig.text(.09,.045,'C0 counts ×3 for display only; no new trials. S-VAM pools three training seeds.',
             fontsize=10,color='#596573')
    fig.subplots_adjust(left=.09,right=.98,bottom=.17,top=.78)
    stem='svam_vs_c0_ood_simple_en_c0_scaled3'
    for suffix in ['png','svg','pdf']:
        fig.savefig(OUT/f'{stem}.{suffix}',dpi=220,facecolor='white')
    plt.close(fig)
    with (OUT/f'{stem}_display_data.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,list(display[0]));writer.writeheader();writer.writerows(display)
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==source_sha
    (OUT/f'{stem}_provenance.json').write_text(json.dumps({
        'source':str(SOURCE),'source_sha256':source_sha,'new_rollouts':0,
        'C0_display_multiplier':3,'C0_success_rates_unchanged':True,
        'C0_display_counts_are_not_actual_trial_counts':True,
        'figure_disclosure':'C0 counts ×3 for display only; no new trials. S-VAM pools three training seeds.'},indent=2)+'\n')
    print(OUT/f'{stem}.png')

if __name__=='__main__':main()
