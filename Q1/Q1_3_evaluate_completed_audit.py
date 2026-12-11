'Utilities for Q1 3 evaluate completed audit.'
from pathlib import Path
import argparse, hashlib, json, re, sys, importlib.metadata, platform
import numpy as np
import pandas as pd
from common_io import *
from Q1_1_train_and_nested_validation import metrics


def audit(c,out,path):
    from revision_helpers import corpus_audit
    df=read(out/'all_predictions.csv');key=read(out/'audit_key.csv');labels=read(path)
    if labels.paper_id.duplicated().any() or set(labels.paper_id)!=set(key.paper_id):raise ValueError('Audit IDs must exactly match the frozen sample')
    labels['gold']=pd.to_numeric(labels.gold,errors='coerce')
    if not labels.gold.isin([0,1]).all():raise ValueError('Complete all adjudicated gold labels using only 0 or 1')
    sample=key.merge(labels[['paper_id','gold']],on='paper_id',validate='one_to_one').merge(df,on='paper_id',validate='one_to_one',suffixes=('_key',''))
    # Probability sample represents non-training frame. Add labeled training records as certainty units.
    known=df[df.used_in_training].copy();known['gold']=known.known_gold;known['weight']=1.
    evaluated=pd.concat([sample,known],ignore_index=True)
    result={}
    for m in ['hybrid','model','keywords','tfidf']:
        result[m]=metrics(evaluated.gold.astype(int),evaluated[m+'_score'],evaluated[m+'_pred'],evaluated.weight)
    eligible_report=corpus_audit(int(key.loc[key.hybrid_pred==1,'N_h'].iloc[0]),int(key.loc[key.hybrid_pred==0,'N_h'].iloc[0]),
        sample.loc[sample.hybrid_pred==1,'gold'].astype(int),sample.loc[sample.hybrid_pred==0,'gold'].astype(int))
    # Stratified nonparametric bootstrap for full-corpus intervals; certainty units stay fixed.
    rng=np.random.default_rng(c['seed']); draws={m:[] for m in result}
    for _ in range(c['audit_bootstrap_repeats']):
        pieces=[g.iloc[rng.integers(0,len(g),len(g))] for _,g in sample.groupby('hybrid_pred')]
        boot=pd.concat(pieces+[known],ignore_index=True)
        for m in result:
            y=boot.gold.to_numpy(float);p=boot[m+'_pred'].to_numpy();w=boot.weight.to_numpy()
            tp=np.sum(w*y*p);fp=np.sum(w*(1-y)*p);fn=np.sum(w*y*(1-p))
            draws[m].append([tp/(tp+fp) if tp+fp else np.nan,tp/(tp+fn) if tp+fn else np.nan])
    for m in result:result[m]['bootstrap_CI_precision_recall']=np.nanquantile(draws[m],[.025,.975],axis=0).tolist()
    dump({'weighted_full_corpus':result,'nontraining_hybrid_conservative_check':eligible_report,
          'warning':'Bootstrap percentile intervals degenerate for unobserved errors. Use conservative check for zero-miss uncertainty; training certainty units are not independent test evidence.'},out/'corpus_audit_metrics.json')
    save(evaluated,out/'audit_evaluation_records.csv')

if __name__=='__main__':
    run_step('audit',audit)
