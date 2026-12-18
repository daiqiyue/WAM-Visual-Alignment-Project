"""Static slide figures from preserved measurements; CPU only, no new evaluation."""
from pathlib import Path
import csv
import hashlib
import json
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
BLUE, TEAL = '#486A9B', '#159A8C'
SEEDS = ['#386CB0', '#DF7F26', '#30915A']

def read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_csv(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def exports(fig, name):
    for suffix in ['png', 'svg', 'pdf']:
        fig.savefig(OUT/(name+'.'+suffix), dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)

def success_plot(rows, chinese=False, dark=False):
    font_path = '/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc'
    if chinese:
        # Use the installed CJK font, without altering the environment.
        import subprocess
        font_path = subprocess.check_output(
            ['fc-match','-f','%{file}','Noto Sans CJK SC'], text=True).strip()
    font = FontProperties(fname=font_path) if chinese else FontProperties(family='DejaVu Sans')
    bg, fg, grid = ('#191919', '#F3F4F6', '#41454A') if dark else ('white', '#202B3A', '#DDE3EA')
    fig, ax = plt.subplots(figsize=(16,9), facecolor=bg)
    ax.set_facecolor(bg)
    x = np.arange(3)
    for mi, (method, color) in enumerate([('C0_reference', BLUE), ('svam_cosmos', TEAL)]):
        own = [r for r in rows if r['method']==method]
        bars = ax.bar(x+(-.19 if mi==0 else .19), [r['success_percent'] for r in own],
                      width=.32, color=color, zorder=3)
        for bar, row in zip(bars, own):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2.2,
                    f"{row['success_percent']:.1f}%\n({row['successes']}/{row['rollouts']})",
                    ha='center', va='bottom', color=fg, fontsize=17,
                    fontweight='bold' if mi else 'normal', linespacing=1.45)
    categories = ['光照','背景纹理','传感器扰动'] if chinese else ['Lighting','Background textures','Sensor corruptions']
    ax.set_xticks(x, categories, fontproperties=font, fontsize=21)
    ax.set_ylim(0,104)
    ax.set_xlim(-.65,2.65)
    ax.set_yticks(np.arange(0,101,20))
    ax.set_ylabel('成功率（%）' if chinese else 'Success rate (%)', fontproperties=font, fontsize=19, labelpad=16)
    ax.tick_params(axis='both', colors=fg, labelsize=17, length=0, pad=12)
    ax.yaxis.label.set_color(fg)
    ax.grid(axis='y', color=grid, linewidth=.8, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    legend_labels = ['原 DiT4DiT / C0','S-VAM'] if chinese else ['Released DiT4DiT / C0','S-VAM']
    handles = [plt.Rectangle((0,0),1,1,color=c) for c in [BLUE,TEAL]]
    legend = fig.legend(handles,legend_labels,loc='upper center',bbox_to_anchor=(.53,.855),
                        ncol=2,frameon=False,prop=font.copy(),fontsize=17,
                        columnspacing=3.5,handlelength=1.4)
    for label in legend.get_texts():
        label.set_color(fg)
        label.set_fontsize(18)
    title = '不同视觉扰动下的任务成功率' if chinese else 'Control success under visual perturbations'
    subtitle = 'LIBERO-Plus Long 视觉子集｜发布版 DiT4DiT 与 Cosmos S-VAM 改编版' if chinese else 'LIBERO-Plus Long visual subset | Released DiT4DiT vs. Cosmos S-VAM adaptation'
    fig.text(.075,.94,title,fontproperties=font,fontsize=29,fontweight='bold',color=fg)
    fig.text(.075,.89,subtitle,fontproperties=font,fontsize=16,color=fg,alpha=.82)
    footer = ('标签：成功率（成功数/rollout 数）。C0：1 个发布模型；S-VAM：3 个训练 seed 汇总。'
              if chinese else 'Labels: success rate (successes / rollouts). C0: one released policy; S-VAM: pooled over three training seeds.')
    fig.text(.075,.065,footer,fontproperties=font,fontsize=13,color=fg,alpha=.86)
    fig.subplots_adjust(left=.09,right=.97,bottom=.18,top=.77)
    exports(fig,'svam_vs_c0_ood_'+('zh' if chinese else 'en')+('_dark' if dark else ''))

def loss_plot(points, repeat):
    fig, axs = plt.subplots(1,2,figsize=(16,7),facecolor='white')
    for ax, branch, title in zip(axs,['semantic','geometry'],['Semantic: DINOv2 targets','Geometry: DA3 targets']):
        key=branch+'_future_mse'
        for seed,color in enumerate(SEEDS):
            for split,style,alpha in [('train','--',.55),('validation','-',1.)]:
                own=sorted([r for r in points if int(r['seed'])==seed and r['split']==split],key=lambda r:int(r['step']))
                ax.plot([int(r['step']) for r in own],[float(r[key]) for r in own],
                        linestyle=style,color=color,alpha=alpha,marker='o',markersize=3.5,linewidth=1.6)
        baseline=repeat[branch]['future_MSE']
        ax.axhline(baseline,color='#737D89',linestyle=':',linewidth=2)
        final=[float(r[key]) for r in points if r['step']=='8000' and r['split']=='validation']
        ax.text(.97,.92,f'8k validation mean: {statistics.mean(final):.4f}\nRepeat-current: {baseline:.4f}',
                transform=ax.transAxes,ha='right',va='top',fontsize=13,
                bbox=dict(facecolor='white',edgecolor='#E1E5EA',boxstyle='round,pad=.5'))
        ax.set_title(title,fontsize=17,pad=12)
        ax.set_xlabel('Decoupler optimizer updates',fontsize=13)
        ax.set_ylabel('Future feature MSE (T1–T4)',fontsize=13)
        ax.set_xlim(-100,8200)
        ax.grid(alpha=.18)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=11)
    handles=[Line2D([0],[0],color=c,label=f'Seed {s}') for s,c in enumerate(SEEDS)]
    handles += [Line2D([0],[0],color='#344050',linestyle='-',label='Validation'),
                Line2D([0],[0],color='#344050',linestyle='--',label='Train probe'),
                Line2D([0],[0],color='#737D89',linestyle=':',label='Repeat-current teacher')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.88),ncol=6,frameon=False,fontsize=11)
    fig.text(.06,.945,'S-VAM distillation: measured alignment progress',fontsize=24,fontweight='bold',color='#202B3A')
    fig.text(.06,.045,'All saved measurements; no smoothing. Lines are visual guides. Train probe: 30 clips; validation: 30 clips / 10 disjoint episodes.',fontsize=11,color='#526070')
    fig.text(.06,.018,'Two branches have different teacher feature spaces; their MSE scales should not be ranked against each other. No new training or inference.',fontsize=10,color='#526070')
    fig.subplots_adjust(left=.065,right=.97,top=.76,bottom=.16,wspace=.25)
    exports(fig,'svam_future_alignment_loss')

def main():
    inputs=[ROOT/'formal_by_seed_v3.csv',ROOT/'alignment/v5/learning/svam_measured_points.csv',
            ROOT/'alignment/v5/learning/repeat_current_CPU.json']
    source_hash={str(p.relative_to(ROOT)):sha(p) for p in inputs}
    results=read(inputs[0]);success=[]
    for method,seeds in [('C0_reference',1),('svam_cosmos',3)]:
        own=[r for r in results if r['method']==method]
        assert len(own)==seeds
        for category,prefix in [('Lighting','light'),('Background textures','background'),('Sensor corruptions','noise')]:
            s=sum(int(r[prefix+'_successes']) for r in own)
            n=sum(int(r[prefix+'_episodes']) for r in own)
            success.append({'method':method,'category':category,'successes':s,'rollouts':n,
                            'success_percent':100*s/n,'trained_policy_count':seeds})
    assert [(r['successes'],r['rollouts']) for r in success]==[(23,29),(4,30),(17,30),(70,87),(16,90),(51,90)]
    save_csv(OUT/'ood_success_source.csv',success)
    points=read(inputs[1]);repeat=json.loads(inputs[2].read_text())['mean']
    final=[]
    for seed in range(3):
        raw=ROOT/f'alignment/v3/outputs/distillation/seed{seed}/validation_08000.json'
        source_hash[str(raw.relative_to(ROOT))]=sha(raw)
        measured=json.loads(raw.read_text())
        for split in ['train','validation']:
            row=next(r for r in points if r['step']=='8000' and int(r['seed'])==seed and r['split']==split)
            original=[r for r in measured['samples'] if r['split']==split]
            for key in ['semantic_mse','geometry_mse','semantic_future_mse','geometry_future_mse']:
                assert abs(float(row[key])-statistics.mean(r[key] for r in original))<1e-12
            final.append({'seed':seed,'step':8000,'split':split,'clips':30,
                **{k:float(row[k]) for k in ['semantic_mse','geometry_mse','semantic_future_mse','geometry_future_mse','semantic_future_cosine','geometry_future_cosine']},
                'summed_all_time_MSE':float(row['semantic_mse'])+float(row['geometry_mse']),
                'summed_future_MSE':float(row['semantic_future_mse'])+float(row['geometry_future_mse'])})
    save_csv(OUT/'svam_alignment_loss_8000.csv',final)
    mean={}
    for split in ['train','validation']:
        rs=[r for r in final if r['split']==split]
        mean[split]={k:statistics.mean(r[k] for r in rs) for k in rs[0] if k not in ['seed','step','split','clips']}
    summary={'checkpoint_updates':8000,'seeds':[0,1,2],'train_probe_clips':30,'validation_clips':30,'validation_episodes':10,
        'three_seed_means':mean,'repeat_current_teacher':repeat,
        'distillation_training_objective':'semantic all-time MSE + geometry all-time MSE; includes T0–T4',
        'future_metrics':'T1–T4 only; checkpoint selection uses summed future validation MSE',
        'policy_training_alignment_field':'0.0 placeholder; frozen decouplers, no auxiliary alignment term during action adaptation',
        'new_training_or_GPU_inference':False,'input_sha256':source_hash}
    (OUT/'loss_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    plt.rcParams.update({'font.size':14,'svg.fonttype':'none','pdf.fonttype':42})
    success_plot(success,chinese=True)
    success_plot(success,chinese=True,dark=True)
    success_plot(success,chinese=False)
    loss_plot(points,repeat)
    assert source_hash=={name:sha(ROOT/name) for name in source_hash}
    (OUT/'README.md').write_text('''# Slide figures from preserved v3/v5 evidence

Main result: `svam_vs_c0_ood_zh.png`; dark Chinese: `_zh_dark.png`; English: `_en.png`.
Each also has SVG/PDF exports. Labels are actual pooled counts, not independent rollout-seed estimates.
C0 is one released policy; S-VAM pools three trained policies. Same fixed LIBERO-Plus Long visual subset.

`svam_future_alignment_loss.png` shows all saved train-probe/validation future-feature MSE points.
The missing seed0/1500 point is not fabricated. Lines join measured markers as visual guides.
Targets use generated video, while repeat-current is an offline teacher reference, not the closed-loop intervention.
Full optimized T0–T4 MSE, future-only metrics and their three-seed means are in the CSV/JSON.
Policy-stage alignment_loss=0 means no auxiliary term is computed, not perfect feature alignment.

Rebuild on CPU with the existing models environment, setting MPLCONFIGDIR and XDG_CACHE_HOME to writable /tmp folders.
No policy inference, training, download or Slurm job is involved; original source files are hash-checked unchanged.
''')
    print(json.dumps(summary['three_seed_means'],indent=2))
    print('Saved requested success-rate figures, loss curves, vector exports and source measurements.')

if __name__=='__main__':main()
