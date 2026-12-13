"""Rebuild paired threshold comparisons from stored test metrics. No refit."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
import numpy as np
from style import ORDER, OURS, LABEL, DS, DS_LABEL

ROOT = Path(__file__).resolve().parents[1]
MODELS = ORDER[:-1]
FUZZY = OURS[:-1]
RULES = ['fixed', 'mixed', 'tuned']
SCOPE = DS + ['overall']
SHOW = ['LR', 'RF', 'GBDT', 'RF_balanced', 'FuzzySynergy', 'V3B']
NAMES = [LABEL[m] for m in SHOW]
plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':9.6,
                     'axes.labelsize':9.8,'axes.titlesize':10.2,
                     'xtick.labelsize':9.2,'ytick.labelsize':9.2,
                     'pdf.fonttype':42,'svg.fonttype':'none',
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.labelcolor':'#233b52','text.color':'#193651'})

def collect():
    x = pd.read_csv(ROOT.parent/'results_v3/runs.csv')
    keys = ['dataset','seed','fold','model']
    expected = pd.MultiIndex.from_product([DS, range(5), range(5), MODELS], names=keys)
    assert len(x)==len(expected)==2625 and x.status.eq('ok').all()
    assert x.set_index(keys).index.sort_values().equals(expected.sort_values())
    assert np.isfinite(x[['f1_tau','mcc_tau','f1_05','mcc_05']]).all().all()
    assert x.tau.isin(np.arange(20,81,5)/100).all()
    groups = []
    for rule in RULES:
        use = x.model.isin(FUZZY) if rule=='mixed' else rule=='tuned'
        tmp = x[keys].copy()
        for metric in ['mcc','f1']:
            tmp[metric] = np.where(use,x[metric+'_tau'],x[metric+'_05'])
        for ds in SCOPE:
            subset = tmp if ds=='overall' else tmp[tmp.dataset==ds]
            g = subset.groupby('model')[['mcc','f1']].mean().loc[MODELS]
            g[['mcc_rank','f1_rank']] = g.round(12).rank(ascending=False,method='min').astype(int)
            groups.append(g.assign(dataset=ds, rule=rule, splits=len(subset)//len(MODELS)))
    out = pd.concat(groups).reset_index().set_index(['dataset','rule','model']).sort_index()
    for ds in SCOPE:
        for m in MODELS:
            source = 'tuned' if m in FUZZY else 'fixed'
            for col in ['mcc','f1']:
                assert out.loc[(ds,'mixed',m),col]==out.loc[(ds,source,m),col]
    return out

def tables(df):
    for rule,caption in zip(RULES,['统一固定阈值（全部模型取 0.5）',
                                  '第一版混合规则（仅模糊族选择阈值）',
                                  '统一验证集选阈值（全部模型按验证集 MCC 选择）']):
        lines = [r'\begin{table}[H]\centering\small',
                 r'\caption{'+caption+r'}\label{tab:th-'+rule+'}',
                 r'\setlength{\tabcolsep}{8pt}\begin{tabular}{lp{25mm}r rrr rrr}',
                 r'\toprule',
                 r' & \multicolumn{2}{c}{MCC 最高者} & \multicolumn{3}{c}{FS-FGAM-FWE} & \multicolumn{3}{c}{A-FGAM-FWE} \\',
                 r'\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}',
                 r'数据集 & 模型 & MCC & F1 & MCC & 名次 & F1 & MCC & 名次 \\',r'\midrule']
        for ds in SCOPE:
            part = df.loc[ds,rule]
            best = part[part.mcc_rank==1]
            winner = best.index[0]
            line = [DS_LABEL.get(ds,r'\rowcolor{ourrow} 五集均值'),LABEL[winner]+(r'$^\dagger$' if len(best)>1 else ''),
                    f'{best.mcc.iloc[0]:.4f}']
            for model in ['FuzzySynergy','V3B']:
                row = part.loc[model]
                rank = int(row.mcc_rank)
                line += [f'{row.f1:.4f}',f'{row.mcc:.4f}',r'\textbf{1}' if rank==1 else str(rank)]
            lines.append(' & '.join(line)+r' \\')
        lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
        (ROOT/'tables'/f'tab_th_{rule}.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
    macros=[]
    for scope,ds in [('All','overall'),('G','gmsc')]:
        for suffix,rule in zip(['Fix','Mix','Opt'],RULES):
            for short,m in [('A','V3B'),('RF','RF'),('GB','GBDT'),('FS','FuzzySynergy')]:
                row = df.loc[ds,rule,m]
                for key,val in [('M',f'{row.mcc:.4f}'),('F',f'{row.f1:.4f}'),('R',str(int(row.mcc_rank)))]:
                    macros.append(r'\newcommand{\Th'+scope+suffix+short+key+'}{'+val+'}')
    (ROOT/'threshold_numbers.tex').write_text('\n'.join(macros)+'\n',encoding='utf8')

def save(fig, name):
    for ext in ['pdf','svg','png']:
        fig.savefig(ROOT/'figures'/f'fig_th_{name}.{ext}',dpi=200,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)

def figures(df):
    cmap=LinearSegmentedColormap.from_list('rank',['#154662','#4c8ca0','#e5f1f3','#f4f6f7'])
    fig,axes = plt.subplots(1,2,figsize=(7.4,2.75),sharey=True)
    fig.subplots_adjust(wspace=.09)
    for i,(ax,ds,title) in enumerate(zip(axes,['overall','gmsc'],['(a) Five datasets','(b) GMSC'])):
        a=np.array([[df.loc[(ds,r,m),'mcc_rank'] for r in RULES] for m in SHOW])
        ax.imshow(a,aspect='auto',cmap=cmap,vmin=1,vmax=21)
        ax.set_xticks(range(3),['Fixed','Mixed','Tuned'])
        ax.set_yticks(range(len(SHOW)),NAMES)
        ax.set_title(title,loc='left',size=10.4,weight='bold',pad=8)
        ax.tick_params(length=0,pad=5)
        ax.spines[['left','bottom']].set_visible(False)
        for (y,x),v in np.ndenumerate(a):
            ax.text(x,y,str(v),ha='center',va='center',color='white' if v<=8 else '#133b54',
                    weight='bold',fontsize=9.6)
        ax.axhline(3.5,color='white',lw=2)
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((-.5,len(SHOW)-1-.5),3,1.0,
                                   fill=False,edgecolor='#9B2226',lw=2.0,clip_on=False))
    save(fig,'ranks')

    fig,axes=plt.subplots(1,2,figsize=(7.4,2.62),sharey=True)
    fig.subplots_adjust(wspace=.13)
    row_col=['#6C8A99']*4+['#B4544A','#9B2226']
    for ax,metric,title in zip(axes,['f1','mcc'],['(a) GMSC   /   F1','(b) GMSC   /   MCC']):
        a = df.loc['gmsc','fixed'].loc[SHOW,metric].to_numpy()
        b = df.loc['gmsc','tuned'].loc[SHOW,metric].to_numpy()
        y=np.arange(len(SHOW))
        ax.hlines(y,a,b,color='#AEBEC7',lw=2.2,zorder=1)
        for j in range(len(SHOW)):
            ax.scatter(a[j],y[j],s=48,color='white',edgecolors=row_col[j],zorder=3,lw=1.7)
            ax.scatter(b[j],y[j],s=38,color=row_col[j],zorder=4)
        ax.set_yticks(y,NAMES)
        ax.set_ylim(len(SHOW)-.55,-.55)
        lo,hi=min(a.min(),b.min()),max(a.max(),b.max())
        ax.set_xlim(lo-.015,hi+.062)
        for j,diff in enumerate(b-a):
            ax.text(hi+.060,j,f'{diff:+.4f}',ha='right',va='center',size=8.6,
                    color=row_col[j])
        ax.set_title(title,loc='left',size=10.4,weight='bold',pad=9)
        ax.spines[['left','bottom']].set_visible(False)
        ax.tick_params(length=0,pad=5)
        ax.set_xticks(np.arange(np.ceil(lo*20),np.floor(hi*20)+1)/20)
        ax.grid(axis='x',color='#e7ecee')
        ax.set_axisbelow(True)
    save(fig,'changes')

if __name__=='__main__':
    data=collect()
    data.to_csv(ROOT/'data/thresholds.csv')
    tables(data)
    figures(data)
    print(f'{len(data)} comparisons verified and exported')
