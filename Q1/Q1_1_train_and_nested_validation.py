'Utilities for Q1 1 train and nested validation.'
from pathlib import Path
import argparse, hashlib, json, re, sys, importlib.metadata, platform
import numpy as np
import pandas as pd
from common_io import *
from common_keywords import keywords
from common_embeddings import embeddings
from precision_policy import choose_threshold, rank_candidate, POLICY_VERSION
from common_reporting import Progress, metric_line, training_summary
from time import perf_counter


def model(y,seed,params=None):
    from xgboost import XGBClassifier
    params=params or dict(max_depth=4,min_child_weight=3,reg_alpha=.1,reg_lambda=1.)
    return XGBClassifier(n_estimators=500,learning_rate=.03,subsample=.9,
        colsample_bytree=.9,gamma=.1,eval_metric='auc',
        scale_pos_weight=float((y==0).sum()/max((y==1).sum(),1)),
        random_state=seed,n_jobs=4,**params)


def baseline(seed):
    from sklearn.pipeline import make_pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=1,max_features=50000),
                         LogisticRegression(C=1.,max_iter=3000,random_state=seed))


def metrics(y,s,p,w=None):
    from sklearn.metrics import precision_recall_fscore_support,roc_auc_score,confusion_matrix
    a,b,f,_=precision_recall_fscore_support(y,p,average='binary',sample_weight=w,zero_division=0)
    return dict(precision=a,recall=b,F1=f,AUC=roc_auc_score(y,s,sample_weight=w) if len(set(y))==2 else None,
                confusion_matrix=confusion_matrix(y,p,labels=[0,1],sample_weight=w).tolist())


def fit(c,out):
    import joblib
    from sklearn.model_selection import StratifiedKFold
    started=perf_counter()
    print('Q1_1: loading training data and preparing text features...',flush=True)
    df=training(c);save(df,out/'training_records.csv')
    X=embeddings(df,c,out,c['classification_adapter'],True); y=df.gold.to_numpy();text=df.text.to_numpy()
    k,_=keywords(text,c['keyword_policy']); methods=['model','hybrid','keywords','tfidf']
    oof={m:np.zeros(len(df)) for m in methods}; decisions={m:np.zeros(len(df),int) for m in methods}
    if y.size<10 or np.bincount(y).min()<c['outer_folds']:raise ValueError('Insufficient examples per class for the requested outer folds')
    def inner(ids,seed,description):
        if np.bincount(y[ids],minlength=2).min()<c['inner_folds']:raise ValueError('Insufficient examples per class for inner folds')
        splits=list(StratifiedKFold(c['inner_folds'],shuffle=True,random_state=seed).split(ids,y[ids]))
        reports=[]
        with Progress((len(c['model_candidates'])+1)*len(splits),description,' fits') as progress:
            for index,params in enumerate(c['model_candidates']):
                scores=np.zeros(len(ids))
                for tr,va in splits:
                    a,b=ids[tr],ids[va];clf=model(y[a],seed,params).fit(X[a],y[a])
                    scores[va]=clf.predict_proba(X[b])[:,1]
                    progress.update()
                info,curve=choose_threshold(y[ids],scores,c['target_precision'],c['minimum_validation_positives'])
                reports.append(dict(candidate=index,params=params,selection=info,threshold_curve=curve))
            best=max(reports,key=lambda r:rank_candidate(r['selection']))
            tf=np.zeros(len(ids))
            for tr,va in splits:
                a,b=ids[tr],ids[va];base=baseline(seed).fit(text[a],y[a]);tf[va]=base.predict_proba(text[b])[:,1]
                progress.update()
        tfinfo,tfcurve=choose_threshold(y[ids],tf,c['target_precision'],c['minimum_validation_positives'])
        t=best['selection']['threshold'];ts=dict(model=t,hybrid=t,keywords=.65,tfidf=tfinfo['threshold'])
        return ts,best['params'],dict(chosen_candidate=best['candidate'],candidates=reports,tfidf_selection=tfinfo,tfidf_threshold_curve=tfcurve)
    fold_rows=[];fold_ids=np.zeros(len(df),int)
    for fold,(tr,te) in enumerate(StratifiedKFold(c['outer_folds'],shuffle=True,random_state=c['seed']).split(X,y)):
        print(f"""
Outer fold {fold+1}/{c["outer_folds"]}: train={len(tr)}, test={len(te)}.""",flush=True)
        ts,params,selection=inner(tr,c['seed']+fold,f'Fold {fold+1} inner training')
        dump(selection,out/f'inner_selection_fold_{fold}.json')
        clf=model(y[tr],c['seed'],params).fit(X[tr],y[tr]);base=baseline(c['seed']).fit(text[tr],y[tr])
        s={'model':clf.predict_proba(X[te])[:,1],'keywords':k[te],'tfidf':base.predict_proba(text[te])[:,1]}
        s['hybrid']=s['model'].copy();fold_ids[te]=fold
        for m in methods:
            pred=(s[m]>=ts[m]).astype(int);oof[m][te]=s[m];decisions[m][te]=pred
            fold_rows.append({'fold':fold,'method':m,'threshold':ts[m],**metrics(y[te],s[m],pred)})
        print(metric_line(f'Fold {fold+1} results',next(r for r in reversed(fold_rows) if r['method']=='model')),flush=True)
    report={m:metrics(y,oof[m],decisions[m]) for m in methods}
    dump({'note':'Nested parameter and precision-threshold selection; not a corpus guarantee. hybrid aliases model; keywords diagnostic only.',
          'pooled_oof':report,'folds':fold_rows},out/'nested_cv_metrics.json')
    result=df[['paper_id','gold']].copy();result['outer_fold']=fold_ids
    for m in methods:result[m+'_oof_score']=oof[m];result[m+'_oof_pred']=decisions[m]
    save(result,out/'nested_oof_predictions.csv')
    print('\nOuter validation completed; selecting final parameters and fitting all training records...',flush=True)
    ts,params,selection=inner(np.arange(len(df)),c['seed']+100,'Final parameter selection')
    dump(selection,out/'final_development_selection.json')
    artifact={'policy_version':POLICY_VERSION,'selected_model_params':params,'classifier':model(y,c['seed'],params).fit(X,y),'baseline':baseline(c['seed']).fit(text,y),
              'thresholds':ts,'config':c,'training_ids':df.paper_id.tolist()}
    joblib.dump(artifact,out/'screening_model.joblib');dump(ts,out/'frozen_thresholds.json')
    save(df[['paper_id','gold','text']],out/'training_identity.csv')
    training_summary(c,out,df,report,fold_rows,params,ts,selection,perf_counter()-started)

if __name__=='__main__':
    run_step('train',fit)
