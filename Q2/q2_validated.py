"""Validated Q2 workflow. CSV/JSON operations need only Python standard library."""
import argparse,csv,json,hashlib,random,re,math
from pathlib import Path
from revision_helpers import label_set_metrics,wilson_interval

def read(path):
    csv.field_size_limit(20000000)
    for enc in ('utf-8-sig','gb18030'):
        try:
            with open(path,encoding=enc,newline='') as f:return list(csv.DictReader(f))
        except UnicodeDecodeError:pass
    raise ValueError('Unsupported encoding')

def save(path,rows):
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def dump(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def select(scores,names,t):return [n for n in names if float(scores['similarity_'+n])>=t]
def keys(r):
    out={'id:'+r['paper_id']}
    title=re.sub(r'\W+','',r.get('Article Title','').lower())
    doi=re.sub(r'^https?://(?:dx\.)?doi.org/','',r.get('DOI','').strip().lower())
    if title:out.add('title:'+title)
    if doi:out.add('doi:'+doi)
    return out

def prepare(a):
    out=Path(a.out)
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new empty output directory')
    rows=read(a.input);ids=[r['paper_id'] for r in rows]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate paper_id')
    if a.dev<1 or a.test<1 or a.test>=len(rows):raise ValueError('Invalid sample sizes')
    rng=random.Random(a.seed);test=rng.sample(sorted(rows,key=lambda r:r['paper_id']),a.test)
    # Transitive connected duplicate groups cannot cross the development/test boundary.
    blocked=set().union(*(keys(r) for r in test))
    while True:
        expanded=blocked|set().union(*(keys(r) for r in rows if keys(r)&blocked))
        if expanded==blocked:break
        blocked=expanded
    pool=[r for r in rows if not keys(r)&blocked]
    if len(pool)<a.dev:raise ValueError('Too few independent development records')
    dev=rng.sample(pool,a.dev);out.mkdir(parents=True,exist_ok=True)
    save(out/'corpus.csv',rows)
    for name,sample in [('development',dev),('test',test)]:
        save(out/(name+'_to_label.csv'),[{**{k:r.get(k,'') for k in ['paper_id','Article Title','Abstract','Publication Year']},'gold_disciplines':'','evidence':'','annotator_1':'','annotator_2':'','adjudication':''} for r in sample])
    dump(out/'split.json',{'seed':a.seed,'N':len(rows),'development_ids':[r['paper_id'] for r in dev],'test_ids':[r['paper_id'] for r in test],'corpus_hash':digest(out/'corpus.csv'),'test_design':'simple random sample of records; no automatic deduplication','duplicate_group_exclusion':len(rows)-len(pool)-len(test)})

def context(a):
    out=Path(a.out);schema=load(Path(__file__).with_name('anchors_v2.json'));split=load(out/'split.json')
    if digest(out/'corpus.csv')!=split['corpus_hash']:raise ValueError('Frozen corpus changed')
    return out,schema,split

def score(a):
    out,schema,split=context(a)
    if (out/'scores.csv').exists():raise ValueError('Scores already frozen')
    import pandas as pd
    from common_embeddings import embeddings
    from sklearn.metrics.pairwise import cosine_similarity
    c=load(Path(a.config));df=pd.DataFrame(read(out/'corpus.csv'))
    if 'text' not in df:raise ValueError('Corpus requires text column')
    names=list(schema['categories']);texts=[schema['categories'][n]['anchor_text'] for n in names]
    X=embeddings(df,c,out,c['mapping_adapter'],False)
    A=embeddings(pd.DataFrame({'text':texts}),c,out,c['mapping_adapter'],False)
    sims=cosine_similarity(X,A)
    save(out/'scores.csv',[{'paper_id':str(row.paper_id),**{'similarity_'+n:float(sims[i,j]) for j,n in enumerate(names)}} for i,row in enumerate(df.itertuples())])
    dump(out/'score_manifest.json',{'anchors_hash':digest(Path(__file__).with_name('anchors_v2.json')),'scores_hash':digest(out/'scores.csv'),'corpus_hash':split['corpus_hash'],'config':c})

def checked_scores(out):
    manifest=load(out/'score_manifest.json')
    if manifest['anchors_hash']!=digest(Path(__file__).with_name('anchors_v2.json')) or manifest['scores_hash']!=digest(out/'scores.csv') or manifest['corpus_hash']!=digest(out/'corpus.csv'):raise ValueError('Score provenance changed')
    rows=read(out/'scores.csv');result={r['paper_id']:r for r in rows}
    if len(result)!=len(rows) or set(result)!={r['paper_id'] for r in read(out/'corpus.csv')}:raise ValueError('Score IDs mismatch')
    if any(not math.isfinite(float(v)) or not -1.00001<=float(v)<=1.00001 for r in rows for k,v in r.items() if k.startswith('similarity_')):raise ValueError('Invalid cosine score')
    return result

def gold(path,expected,names):
    rows=read(path)
    if len(rows)!=len(expected) or {r['paper_id'] for r in rows}!=set(expected):raise ValueError('Complete exactly the frozen sample; no duplicate IDs')
    result={}
    for r in rows:
        labs=json.loads(r['gold_disciplines'])
        if not isinstance(labs,list) or any(not isinstance(x,str) for x in labs) or len(set(labs))!=len(labs) or not set(labs)<=set(names):raise ValueError('Invalid main discipline labels')
        result[r['paper_id']]=labs
    return result

def binary(pred,gold):
    tp=sum(p and g for p,g in zip(pred,gold));fp=sum(p and not g for p,g in zip(pred,gold));fn=sum(not p and g for p,g in zip(pred,gold));tn=len(pred)-tp-fp-fn
    return {'TN':tn,'FP':fp,'FN':fn,'TP':tp,'gold_support':tp+fn,'predicted_support':tp+fp,'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None,'F1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0}

def metrics(pred,actual,names):
    per={n:binary([n in p for p in pred],[n in g for g in actual]) for n in names}
    return {**label_set_metrics(pred,actual),'macro_F1':sum(v['F1'] for v in per.values())/len(names),'per_class':per,'multiple':binary([len(p)>1 for p in pred],[len(g)>1 for g in actual]),'unassigned_rate':sum(not p for p in pred)/len(pred)}

def calibrate(a):
    out,schema,split=context(a)
    if (out/'frozen_mapping.json').exists():raise ValueError('Threshold already frozen')
    names=[n for n,v in schema['categories'].items() if v['kind']=='edition'];scores=checked_scores(out);g=gold(a.labels,split['development_ids'],names)
    # A fixed shared-threshold grid avoids fitting nine thresholds to small classes.
    grid=[i/100 for i in range(-100,101)]+[1.000001];rows=[]
    for t in grid:
        m=metrics([select(scores[i],names,t) for i in g],list(g.values()),names)
        rows.append({'threshold':t,'macro_F1':m['macro_F1'],'unassigned_rate':m['unassigned_rate']})
    best=max(rows,key=lambda r:(r['macro_F1'],r['threshold']))
    save(out/'development_threshold_scan.csv',rows)
    dump(out/'frozen_mapping.json',{'main_names':names,'threshold':best['threshold'],'objective':'development macro F1; absent classes score zero; ties choose larger threshold','scores_hash':digest(out/'scores.csv'),'development_labels_hash':digest(Path(a.labels)),'development_result':best,'note':'No independent performance claim. Supplementary collections not counted or calibrated.'})

def apply(a):
    out,schema,split=context(a);scores=checked_scores(out);f=load(out/'frozen_mapping.json')
    if digest(out/'scores.csv')!=f['scores_hash']:raise ValueError('Frozen scores changed')
    if (out/'discipline_assignments.csv').exists():raise ValueError('Assignments already exist')
    rows=read(out/'corpus.csv');supp=[n for n,v in schema['categories'].items() if v['kind']=='collection']
    for r in rows:
        p=select(scores[r['paper_id']],f['main_names'],f['threshold']);r['disciplines']=json.dumps(p,ensure_ascii=False);r['breadth']=len(p);r['mapping_status']='unassigned' if not p else 'single' if len(p)==1 else 'multiple'
        for n in supp:r['supplementary_similarity_'+n]=scores[r['paper_id']]['similarity_'+n]
    save(out/'discipline_assignments.csv',rows)
    scan=[]
    for delta in [-.04,-.02,0,.02,.04]:
        t=f['threshold']+delta;ps=[select(scores[r['paper_id']],f['main_names'],t) for r in rows]
        scan.append({'threshold':t,'single_rate':sum(len(p)==1 for p in ps)/len(ps),'multiple_rate':sum(len(p)>1 for p in ps)/len(ps),'unassigned_rate':sum(not p for p in ps)/len(ps),'note':'sensitivity range, not confidence interval'})
    save(out/'mapping_sensitivity_v2.csv',scan)

def evaluate(a):
    out,schema,split=context(a);scores=checked_scores(out);f=load(out/'frozen_mapping.json')
    if f['scores_hash']!=digest(out/'scores.csv'):raise ValueError('Frozen scores changed')
    if (out/'mapping_validation_v2.json').exists():raise ValueError('Test evaluation already saved; do not reuse for tuning')
    g=gold(a.labels,split['test_ids'],f['main_names']);ps=[select(scores[i],f['main_names'],f['threshold']) for i in g];actual=list(g.values());m=metrics(ps,actual,f['main_names']);n=len(actual);k=sum(len(x)>1 for x in actual)
    m.update({'test_n':n,'human_multiple_record_share':k/n,'human_multiple_wilson95':wilson_interval(k,n),'interval_note':'Approximate SRS record-level interval, without finite population correction; not a deduplicated-paper estimate','labels_hash':digest(Path(a.labels)),'frozen_mapping_hash':digest(out/'frozen_mapping.json')})
    dump(out/'mapping_validation_v2.json',m)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','score','calibrate','apply','evaluate']);p.add_argument('--out',required=True);p.add_argument('--input');p.add_argument('--config',default=str(Path(__file__).with_name('config.json')));p.add_argument('--labels');p.add_argument('--dev',type=int,default=300);p.add_argument('--test',type=int,default=200);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    if a.stage=='prepare' and not a.input:p.error('--input required')
    if a.stage in ['calibrate','evaluate'] and not a.labels:p.error('--labels required')
    globals()[a.stage](a)
if __name__=='__main__':main()
