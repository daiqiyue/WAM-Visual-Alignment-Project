"""Plot completed observations only. No model, teacher, optimizer or simulator."""
import csv
import json
import os
from pathlib import Path
import subprocess
from v33.common import sha,write,now
from .common import BASE,ASSETS,plan


def main():
    p=plan();completed=json.loads((BASE/'completed.json').read_text())
    assert completed['status']=='completed_GPU_and_independent_CPU_readonly_attention_diagnosis'
    out=ASSETS/'completed_figures';assert not out.exists();out.mkdir()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=list(csv.DictReader((BASE/'reader_summary.csv').open()))
    colors={'native_dense784':'#326baf','native_pooled32':'#858585','learned32':'#db742d'}
    labels={'native_dense784':'Native 784','native_pooled32':'Pooled 32','learned32':'Learned 32'}
    fig,axes=plt.subplots(1,2,figsize=(9.2,3.65))
    for ax,metric,title in zip(axes,['normalized_entropy','centered_value_fraction'],
            ['Attention entropy (1 = uniform)','Variation across value tokens / value RMS']):
        for route in p['routes']:
            rr=sorted([r for r in rows if r['route']==route and r['reader']!='all'],key=lambda r:int(r['reader']))
            ax.plot([int(r['reader']) for r in rr],[float(r[metric]) for r in rr],
                color=colors[route],label=labels[route],marker='o',markersize=3.5,lw=1.8)
        ax.set_title(title,fontsize=10);ax.set_xlabel('Cross-attention reader (0–7)',fontsize=9)
        ax.set_ylim(0,1.04);ax.set_xticks(range(8));ax.grid(axis='y',alpha=.17)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False,fontsize=8,loc='lower left')
    fig.suptitle('Same frozen checkpoint: different action-memory inputs',fontsize=12)
    fig.text(.5,.015,'20 fixed clean validation windows · 8 action queries · 4 sampling steps · no training or new rollouts',
        ha='center',fontsize=8,color='#555555')
    fig.tight_layout(rect=[0,.055,1,.94])
    fig.savefig(out/'attention_diagnosis.png',dpi=180)
    fig.savefig(out/'attention_diagnosis.pdf')
    plt.close(fig)
    accounting=subprocess.check_output(['sacct','-j','7171960,7171990,7171991','-X','-nP',
        '-o','JobID,JobName,State,ExitCode,ElapsedRaw,AllocTRES'],text=True)
    assert all('COMPLETED|0:0' in row for row in accounting.strip().splitlines())
    gpu_line=next(row for row in accounting.splitlines() if row.startswith('7171990|'))
    gpu_seconds=int(gpu_line.split('|')[4])
    write(BASE/'actual_accounting.json',dict(utc=now(),sacct_raw=accounting,GPU_seconds=gpu_seconds,
        allocated_H100_hours=gpu_seconds/3600,includes='staging/loading/observation/fingerprints/cleanup, not pure inference',
        model_updates=0,new_rollouts=0,new_checkpoints=0,
        figure_paths=[str(out/'attention_diagnosis.png'),str(out/'attention_diagnosis.pdf')],
        figure_source_summary_sha256=sha(BASE/'reader_summary.csv'),
        postprocess_source_sha256=sha(__file__),postprocess_CPU_job=os.environ['SLURM_JOB_ID']))
    write(BASE/'postprocess_completed.json',dict(status='completed_plot_actual_records_only',utc=now(),
        CPU_job=os.environ['SLURM_JOB_ID'],PNG=str(out/'attention_diagnosis.png'),PNG_sha256=sha(out/'attention_diagnosis.png')))
    print('FROZEN_ATTENTION_PLOT_COMPLETE',flush=True)


if __name__=='__main__':main()
