'Utilities for common io.'
from pathlib import Path
import argparse, hashlib, json, re, sys, importlib.metadata, platform
import numpy as np
import pandas as pd


def dump(value, path):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    default=lambda x: x.item() if hasattr(x, 'item') else str(x)), encoding='utf-8')


def read(path):
    path=Path(path)
    if not path.is_file(): raise FileNotFoundError(f'Input file not found; set the actual path in config.json: {path}')
    return pd.read_csv(path, encoding='utf-8-sig') if path.suffix.lower()=='.csv' else pd.read_excel(path)


def save(df, path):
    path=Path(path)
    df.to_csv(path, index=False, encoding='utf-8-sig')


def norm(value):
    return re.sub(r'\s+', ' ', str(value).lower()).strip()


def prepare(df, c, labeled=False):
    df=df.copy().reset_index(drop=True); df.columns=df.columns.astype(str).str.strip()
    title,abstract=c['title_column'],c['abstract_column']
    for col in ([title] if labeled else [title,abstract]):
        if col not in df: raise ValueError(f'Missing required column: {col}; available columns: {list(df.columns)}')
        df[col]=df[col].fillna('').astype(str).str.strip()
    if labeled:
        col=c['label_column']
        if col not in df: raise ValueError(f'Training data lack label column {col}')
        labels=pd.to_numeric(df[col],errors='coerce')
        if not labels.isin([0,1]).all(): raise ValueError('Training labels must be 0 or 1; resolve missing or uncertain labels first')
        df['gold']=labels.astype(int)
    df['title_key']=df[title].map(norm)
    df['paper_id']=df.title_key.map(lambda t: hashlib.sha256(t.encode()).hexdigest()[:24])
    # A conservative title-level key excludes leakage even if UT differs/missing.
    if labeled and df.groupby('paper_id').gold.nunique().gt(1).any():
        raise ValueError('Conflicting labels for the same title; adjudicate before training')
    if labeled:
        text_col=c.get('train_text_column','Text')
        if text_col not in df:
            raise ValueError(f'Missing training text column {text_col}; check train_text_column')
        df['text']=df[text_col].fillna('').astype(str).str.strip()
    else:
        df['text']=df[title]+' [SEP] '+df[abstract]
    return df


def training(c):
    df=prepare(read(c['train_path']),c,True)
    if df[c['title_column']].eq('').any() or df['text'].eq('').any():
        raise ValueError('Training data contain empty titles or texts; complete or exclude them using the inclusion criteria')
    df=df.drop_duplicates('paper_id').reset_index(drop=True)
    if df.gold.nunique()!=2: raise ValueError('Training data must contain positive and negative examples')
    return df

def run_step(step, function):
    'Utilities for common io.'
    parser=argparse.ArgumentParser(description=function.__module__)
    parser.add_argument('--config',default=str(Path(__file__).with_name('config.json')))
    parser.add_argument('--labels',help='Completed audit labels; alternatively set the corresponding configuration path')
    args=parser.parse_args()
    c=json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    out=Path(c['output_dir']);out.mkdir(parents=True,exist_ok=True)
    if step=='train' and (out/'screening_model.joblib').exists():
        raise FileExistsError('The model is frozen; use a new output_dir instead of overwriting evaluated artifacts')
    if step=='map' and (out/'mapping_to_label.xlsx').exists():
        raise FileExistsError('The disciplinary sample is frozen; use a new output directory')
    versions={}
    for package in ['numpy','pandas','scikit-learn','torch','adapters','transformers','xgboost','bertopic']:
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:versions[package]='not installed'
    dump({'step':step,'config':c,'python':platform.python_version(),'versions':versions},out/f'run_{step}.json')
    if step in ['audit','mapping-eval']:
        field='audit_labels_path' if step=='audit' else 'mapping_labels_path'
        labels=args.labels or c.get(field)
        if not labels:parser.error(f'Set {field} in config.json or pass --labels')
        function(c,out,labels)
    else:function(c,out)

