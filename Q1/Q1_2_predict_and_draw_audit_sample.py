'Utilities for Q1 2 predict and draw audit sample.'
from pathlib import Path
import argparse, hashlib, json, re, sys, importlib.metadata, platform
import numpy as np
import pandas as pd
from common_io import *
from common_keywords import keywords, source
from common_embeddings import embeddings
from precision_policy import POLICY_VERSION
from common_reporting import prediction_summary
from time import perf_counter


def clean_corpus(c,out):
    frames=[]
    paths=c['corpus_paths']
    if isinstance(paths,(str,Path)):
        paths=[paths]
    if not isinstance(paths,(list,tuple)) or not paths:
        raise ValueError('corpus_paths must be a path or a nonempty list of paths')
    for path in paths:
        f=read(path);f['input_file']=str(path);frames.append(f)
    df=prepare(pd.concat(frames,ignore_index=True),c);logs=[];raw_count=len(df)
    print(f'Loaded {raw_count} raw records; starting cleaning...',flush=True)
    def keep(mask,reason):
        nonlocal df
        removed=df.loc[~mask].copy();removed['removal_reason']=reason;logs.append(removed)
        df=df.loc[mask].copy()
    for col in [c['year_column'],c['source_column'],c['type_column']]:
        if col not in df:raise ValueError(f'The complete corpus lacks column {col}; an already-selected subset is not a substitute for the full input corpus')
    keep(df[c['title_column']].ne('')&df[c['abstract_column']].ne(''),'missing_text')
    years=pd.to_numeric(df[c['year_column']],errors='coerce');keep(years.between(2016,2025),'outside_year')
    journals=df[c['source_column']].fillna('').astype(str).str.strip().str.upper().replace({'SCIENCE (NEW YORK, N.Y.)':'SCIENCE'})
    df['normalized_source']=journals;keep(journals.isin(['CELL','NATURE','SCIENCE']),'non_cns')
    kinds=df[c['type_column']].fillna('').astype(str)
    keep(~kinds.str.contains('Retract|News|Editorial|Book Review|Interview|Correction|Meeting Abstract',case=False,regex=True),'excluded_type')
    keep(df[c['type_column']].fillna('').astype(str).str.contains('article|review',case=False,na=False),'not_article_review')
    if 'UT' in df:
        u=df.UT.fillna('').astype(str).str.strip();keep(~(u.ne('')&u.duplicated()),'duplicate_nonempty_ut')
    keep(~df.paper_id.duplicated(),'duplicate_title')
    if df.empty:raise ValueError('No publications remain after cleaning; check the input fields and files')
    save(pd.concat(logs,ignore_index=True),out/'cleaning_exclusions.csv')
    save(df,out/'clean_corpus.csv')
    print(f'Cleaning completed: retained {len(df)}, removed {raw_count-len(df)} records (including duplicates and scope exclusions).',flush=True)
    return df.reset_index(drop=True)


def predict(c,out):
    import joblib
    started=perf_counter()
    print('Q1_2: loading the frozen model and screening publications...',flush=True)
    if (out/'audit_key.csv').exists():raise FileExistsError('Predictions and audit sample are frozen; use a new output directory')
    a=joblib.load(out/'screening_model.joblib') # Only load your own local artifacts.
    if a.get('policy_version')!=POLICY_VERSION:raise ValueError('Incompatible model artifact; retrain with this Q1_1 version')
    df=clean_corpus(c,out);frozen=a['config']
    X=embeddings(df,frozen,out,frozen['classification_adapter'],True)
    print('Features ready; predicting scores and matching keywords...',flush=True)
    df['model_score']=a['classifier'].predict_proba(X)[:,1]
    df['tfidf_score']=a['baseline'].predict_proba(df.text)[:,1]
    df['keywords_score'],df['keyword_matches']=keywords(df.text,frozen['keyword_policy'])
    df['hybrid_score']=df.model_score.copy() # No keyword override; compatibility alias
    for m,t in a['thresholds'].items():df[m+'_pred']=(df[m+'_score']>=t).astype(int)
    df['selection_source']=np.select([df.model_pred.eq(1)&df.keywords_pred.eq(1),df.model_pred.eq(1),df.keywords_pred.eq(1)],['both','model_only','keyword_only'],default='neither')
    df['needs_manual_review']=df.model_pred.eq(0)&df.keywords_pred.eq(1)
    df['screening_status']=np.where(df.hybrid_pred.eq(1),'included',np.where(df.needs_manual_review,'review','excluded'))
    identity=read(out/'training_identity.csv').set_index('paper_id').gold
    df['used_in_training']=df.paper_id.isin(a['training_ids'])
    df['known_gold']=df.paper_id.map(identity)
    save(df,out/'all_predictions.csv');save(df[df.hybrid_pred==1],out/'selected_publications.csv')
    save(df.groupby('selection_source').size().rename('count').reset_index(),out/'source_counts.csv')
    save(df[df.needs_manual_review],out/'keyword_review_candidates.csv')
    if df.loc[~df.used_in_training,'hybrid_pred'].nunique()<2:
        print('Non-training records did not form two nonempty audit strata. Predictions saved; no audit sample generated. Inspect before Q1_3.')
        prediction_summary(out,df,a['thresholds']['model'],perf_counter()-started,False)
        return
    audit_sample(c,out,df)
    audit_n=len(read(out/'audit_key.csv'))
    prediction_summary(out,df,a['thresholds']['model'],perf_counter()-started,True,audit_n)


def audit_sample(c,out,df):
    if (out/'audit_key.csv').exists():raise FileExistsError('Audit sample frozen; do not resample in place. Use a new output_dir')
    eligible=df[~df.used_in_training].copy();parts=[]; frame=[]
    for pred,n in [(1,c['audit_positive_n']),(0,c['audit_negative_n'])]:
        group=eligible[eligible.hybrid_pred==pred];n=min(n,len(group))
        if n==0:raise ValueError('Audit sampling requires two nonempty prediction strata')
        sample=group.sample(n,random_state=c['seed']);sample['N_h']=len(group);sample['n_h']=n
        sample['weight']=len(group)/n;parts.append(sample);frame.append({'stratum':pred,'N_h':len(group),'n_h':n})
    sample=pd.concat(parts).sample(frac=1,random_state=c['seed']).reset_index(drop=True)
    save(sample[['paper_id','hybrid_pred','N_h','n_h','weight']],out/'audit_key.csv');dump(frame,out/'audit_frame.json')
    blind=sample[['paper_id',c['title_column'],c['abstract_column']]].copy()
    for col in ['reviewer_1','reviewer_2','gold','evidence','disagreement_resolution']:blind[col]=''
    blind.to_excel(out/'audit_to_label.xlsx',index=False)

if __name__=='__main__':
    run_step('predict',predict)
