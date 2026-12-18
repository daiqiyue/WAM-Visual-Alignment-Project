"""Plot immutable completed fitting logs, not simulator control results."""
import csv,json,os,tempfile
from pathlib import Path
from statistics import mean
from v33.common import sha,write,now
from v111_scratch_multilayer_head.common import BASE as TRAIN,plan
from v112_fresh_head_evaluation.common import ASSETS,BASE as EVALUATION
from v112_fresh_head_evaluation.budget import Budget,used_bytes

BASE=Path(__file__).parent


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES');plan()
    proof=json.loads((TRAIN/'completed.json').read_text())
    assert proof['status']=='completed_fresh_full_multilayer_head20000_GPU_CPU_verified'
    result=proof['result'];out=Path(proof['GPU_result']).parent
    rows=[json.loads(line) for line in (out/'updates.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows]==list(range(1,20001))
    points=result['validation_points'];assert [p['step'] for p in points]==[0,1000,2500,5000,10000,15000,20000]
    for p in points:assert sha(p['path'])==p['sha256'] and p['windows']==142 and p['episodes']==71
    admission=json.loads((EVALUATION/'capacity_admission.json').read_text());assert admission['passed']
    budget=Budget(EVALUATION,ASSETS,limit=admission['own_asset_limit_bytes'],per_case=16000000,max_active=1)
    destination=ASSETS/'learning_figures'/('CPU_'+os.environ['SLURM_JOB_ID'])
    with tempfile.TemporaryDirectory(prefix='v111_plot_') as temporary:
        os.environ['MPLCONFIGDIR']=temporary
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(10.5,4))
        groups=[rows[i:i+100] for i in range(0,len(rows),100)]
        axes[0].scatter([r['step'] for r in rows],[r['action_FM'] for r in rows],s=1,alpha=.08,color='#666666',rasterized=True,label='Raw training loss')
        axes[0].plot([mean(r['step'] for r in g) for g in groups],[mean(r['action_FM'] for r in g) for g in groups],color='#7f8c8d',lw=1,label='100-update training mean')
        axes[0].plot([p['step'] for p in points],[p['mean_action_loss'] for p in points],'-o',color='#245aaa',ms=4,label='Held-out validation')
        axes[0].set_yscale('log');axes[0].set_title('Action flow-matching loss');axes[0].set_ylabel('Loss (log scale)')
        axes[0].legend(frameon=False,fontsize=8)
        late=[p for p in points if p['step']>=5000]
        axes[1].plot([p['step'] for p in late],[p['mean_action_loss'] for p in late],'-o',color='#245aaa',ms=5)
        for p in late:axes[1].annotate(f"{p['mean_action_loss']:.4f}",(p['step'],p['mean_action_loss']),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
        axes[1].set_ylim(.060,.085);axes[1].set_title('Validation: improvement did not continue');axes[1].set_ylabel('Loss (linear scale)')
        axes[1].set_xticks([5000,10000,15000,20000])
        for ax in axes:
            ax.set_xlabel('Optimizer updates');ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
        fig.suptitle('Fresh multilayer action head, frozen Cosmos C0',fontsize=12)
        fig.text(.5,.015,'142 validation windows / 71 episodes. Train/eval differ. Loss is not control success.',ha='center',fontsize=8)
        fig.tight_layout(rect=(0,.045,1,.95))
        # These tiny plot assets consume the already admitted evaluation cap;
        # do not add another unreserved Shared namespace or a trial-history row.
        with budget.locked() as ledger:
            assert used_bytes(ASSETS)+len(ledger['active'])*16000000+1000000<=budget.limit
            assert not destination.exists();destination.mkdir(parents=True)
            for suffix in ['png','pdf']:fig.savefig(destination/('action_loss.'+suffix),dpi=170)
            assert used_bytes(destination)<=1000000
            assert used_bytes(ASSETS)+len(ledger['active'])*16000000<=budget.limit
        plt.close(fig)
    record=dict(utc=now(),status='completed_actual_fresh_head_learning_plot',CPU_job=os.environ['SLURM_JOB_ID'],
        CPU_plot_source_sha256=sha(__file__),training_log_sha256=sha(out/'updates.jsonl'),
        completed_training_sha256=sha(TRAIN/'completed.json'),raw_training_points=20000,validation_points=7,
        files={suffix:dict(path=str(destination/('action_loss.'+suffix)),sha256=sha(destination/('action_loss.'+suffix))) for suffix in ['png','pdf']},
        actual_new_asset_bytes=used_bytes(destination),new_GPU_updates=0,new_rollouts=0,
        interpretation='Late validation regresses versus10k while training loss falls; no automatic continuation, convergence or control-gain claim.')
    write(BASE/'completed.json',record);print(json.dumps(record),flush=True)


if __name__=='__main__':main()
