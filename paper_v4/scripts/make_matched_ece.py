"""Build the common-split ECE table and plot data without any model refit."""
import csv
import json
import math
from pathlib import Path
from statistics import fmean
from style import LABEL, DS, DS_LABEL

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['LR','RF','GBDT','V3A','V3B']
METHODS = ['raw','platt']
KEYS = [(ds,s,f) for ds in DS for s in range(5) for f in range(5 if ds=='gmsc' else 1)]
SNAP = ROOT/'data/common_ece.csv'
OUT = ROOT/'data/matched_ece.csv'

def read_scores():
    src = ROOT.parent/'calibration_m1/runs.csv'
    scores = {}
    with (src if src.exists() else SNAP).open(encoding='utf-8-sig',newline='') as fh:
        for r in csv.DictReader(fh):
            key = r['dataset'],int(r['seed']),int(r['fold'])
            m,t = r['model'],r['method']
            if m not in MODELS or t not in METHODS or key not in KEYS:
                continue
            value=float(r['ece10'])
            if (key,m,t) in scores or not 0<=value<=1:
                raise ValueError(f'Invalid ECE record {key}, {m}, {t}')
            scores[key,m,t]=value
    if len(scores)!=len(KEYS)*len(MODELS)*len(METHODS):
        raise ValueError('Incomplete common-split data')
    return scores

def build():
    scores = read_scores()
    means = {(d,m,t): fmean(scores[k,m,t] for k in KEYS if k[0]==d)
             for d in DS for m in MODELS for t in METHODS}
    ranks = {(d,m): 1+sum(means[d,r,'platt'] < means[d,m,'platt'] for r in MODELS)
             for d in DS for m in MODELS}
    refs = json.loads((ROOT/'data/derived.json').read_text(encoding='utf8'))['calibration']['matched']
    for m in MODELS:
        for t in METHODS:
            avg=fmean(means[d,m,t] for d in DS)
            if not math.isclose(avg, refs[m][t]['ece10'],abs_tol=1e-12,rel_tol=0):
                raise ValueError(f'Common-split mean disagrees with source: {m}, {t}')
    if [ranks[d,'V3B'] for d in DS]!=[2,1,2,2,2]:
        raise ValueError('Review manuscript wording before updating ranks')
    with SNAP.open('w',newline='',encoding='utf8') as fh:
        w=csv.writer(fh)
        w.writerow(['dataset','seed','fold','model','method','ece10'])
        for k in KEYS:
            for m in MODELS:
                for t in METHODS:
                    w.writerow([*k,m,t,scores[k,m,t]])
    lines = [r'\begin{table}[H]\centering\small',
             r'\caption{统一 Platt 校准后各数据集的平均 ECE 及逐划分比较}\label{tab:ece-dataset}',
             r'\setlength{\tabcolsep}{5pt}\begin{tabular}{lrrrrrr}',
             r'\toprule', '模型 & '+' & '.join(DS_LABEL[d] for d in DS)+r' & 本文模型胜次（占比） \\',r'\midrule']
    with OUT.open('w',newline='',encoding='utf8') as fh:
        w=csv.writer(fh)
        w.writerow(['model','scope','n','ece10_raw','ece10_platt','rank_platt','V3B_lower','equal','V3B_higher'])
        for m in MODELS:
            row=[LABEL[m]]
            if m=='V3A':
                lines.append(r'\midrule')
                row[0]=r'\rowcolor{ourrow} '+row[0]
            if m=='V3B':
                row[0]=r'\rowcolor{ourdark} '+row[0]
            for d in DS+['overall']:
                keys=[k for k in KEYS if d=='overall' or k[0]==d]
                diffs=[scores[k,'V3B','platt']-scores[k,m,'platt'] for k in keys]
                counts=[sum(x<0 for x in diffs),diffs.count(0),sum(x>0 for x in diffs)] if m!='V3B' else ['']*3
                if d=='overall':
                    vals=[fmean(means[ds,m,t] for ds in DS) for t in METHODS]
                    rank=1+sum(fmean(means[ds,mm,'platt'] for ds in DS)<vals[1] for mm in MODELS)
                    row.append('--' if m=='V3B' else f'{counts[0]}/{len(keys)}（{100*counts[0]/len(keys):.1f}'+r'\%）')
                else:
                    vals=[means[d,m,t] for t in METHODS]
                    rank=ranks[d,m]
                    value=f'{vals[1]:.5f}'
                    row.append((r'\textbf{'+value+'}') if rank==1 else (r'\underline{'+value+'}' if rank==2 else value))
                w.writerow([m,d,len(keys),*vals,rank,*counts])
            lines.append(' & '.join(row)+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\par\vspace{2pt}',
        r'{\footnotesize\raggedright 注：粗体与下划线分别标出列内最低与次低 ECE。末列统计 A-FGAM-FWE 在同一测试划分上',
        r'ECE 严格低于该行模型的次数和比例。GMSC 占 25 个划分，其余各占 5 个。各划分的训练样本有重叠，比例仅作描述。\par}',
        r'\end{table}'])
    (ROOT/'tables/tab_ece_dataset.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('Checked 45 shared splits, 5 models, 2 methods and all dataset-weighted means.')

if __name__=='__main__':
    build()
