"""Development-only encoding comparison and constrained dual-threshold Q2."""
import argparse,json,shutil,itertools,math
from pathlib import Path
import numpy as np
import q2_validated as b
import q2_dual_threshold as old

RULE='constrained_dual_encoding_comparison_v1'

def select(score,names,rule):
    ranked=sorted(names,key=lambda n:-float(score['similarity_'+n]))
    vals=[float(score['similarity_'+n]) for n in ranked]
    if any(not math.isfinite(v) or not -1.00001<=v<=1.00001 for v in vals):raise ValueError('Invalid cosine scores')
    result=ranked[:1];a=rule['absolute'];r2=rule['relative_second'];r3=rule['relative_third']
    if rule['max_labels']>=2 and vals[0]>0 and vals[1]>=a and vals[1]>=r2*vals[0]:
        result.append(ranked[1])
        if rule['max_labels']==3 and vals[2]>=a and vals[2]>=r3*vals[0]:result.append(ranked[2])
    return result

def evaluate_labels(pred,actual,names):
    m=old.metrics(pred,actual,names)
    def precision_at(rank):
        pairs=[(p[rank],g) for p,g in zip(pred,actual) if len(p)>rank]
        return {'predicted_support':len(pairs),'correct':sum(n in g for n,g in pairs),
                'precision':sum(n in g for n,g in pairs)/len(pairs) if pairs else None}
    # Repair the old field: distinguish rank-2 from all additional labels.
    m['additional_labels_precision']=m.pop('secondary_label_precision')
    m['primary_label']=precision_at(0);m['secondary_label']=precision_at(1);m['third_label']=precision_at(2)
    m['secondary_label_precision']=m['secondary_label']['precision']
    return m

def setup(a):
    out=Path(a.out);source=Path(a.source)
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new empty experiment directory')
    b.context(argparse.Namespace(out=str(source)));b.checked_scores(source)
    config=b.load(source/'score_manifest.json')['config']
    if config.get('mapping_adapter') is not None:raise ValueError('Baseline must be current base-only masked-mean scores')
    out.mkdir(parents=True,exist_ok=True)
    for candidate in ['baseline','proximity']:
        folder=out/candidate;folder.mkdir()
        for name in ['corpus.csv','split.json']:shutil.copy2(source/name,folder/name)
    for name in ['scores.csv','score_manifest.json']:shutil.copy2(source/name,out/'baseline'/name)
    experiment={'rule_version':RULE,'source':str(source.resolve()),'baseline_config':config,
        'proximity_adapter':'allenai/specter2','proximity_pooling':'cls',
        'absolute_grid':[i/100 for i in range(50,101)],'relative_grid':[i/100 for i in range(90,101)],
        'secondary_precision_target':a.p2,'third_precision_target':a.p3,'minimum_support':a.min_support,
        'selection_objective':'development mean Jaccard, then sample F1, then higher absolute/r2/r3; baseline wins exact encoding tie',
        'note':'Empirical precision constraints, not confidence guarantees. Existing split remains previously viewed; no labels copied or promoted.'}
    b.dump(out/'experiment.json',experiment)
    print('Prepared baseline/proximity candidates. Precision targets/support:',a.p2,a.p3,a.min_support)

def download_proximity_adapter(repo,revision,folder):
    # local_dir downloads regular files in current huggingface_hub releases.
    # Restrict to the adapter payload, not README/cache symlink files.
    from huggingface_hub import snapshot_download
    folder=Path(folder)
    print(f'Downloading/checking proximity adapter files: {folder}',flush=True)
    resolved=Path(snapshot_download(repo_id=repo,revision=revision,
        local_dir=str(folder),allow_patterns=['adapter_config.json','pytorch_adapter.bin'],max_workers=1))
    required=['adapter_config.json','pytorch_adapter.bin']
    if any(not (resolved/name).is_file() or (resolved/name).stat().st_size==0 for name in required):
        raise ValueError(f'Adapter download incomplete: {resolved}')
    json.loads((resolved/'adapter_config.json').read_text(encoding='utf-8'))
    return resolved


def score(a):
    root=Path(a.out);e=b.load(root/'experiment.json');out=root/'proximity'
    b.context(argparse.Namespace(out=str(out)))
    if (out/'scores.csv').exists():raise ValueError('Proximity scores already frozen')
    from transformers import AutoTokenizer
    from adapters import AutoAdapterModel
    from sklearn.metrics.pairwise import cosine_similarity
    import torch
    from common_reporting import Progress
    c=e['baseline_config'].copy();c['mapping_adapter']=e['proximity_adapter'];c['pooling']='cls'
    device=('cuda' if torch.cuda.is_available() else 'cpu') if c['device']=='auto' else c['device']
    torch.manual_seed(c['seed']);tok=AutoTokenizer.from_pretrained(c['base_model'],revision=c['base_revision'])
    model=AutoAdapterModel.from_pretrained(c['base_model'],revision=c['base_revision'])
    adapter_dir=download_proximity_adapter(c['mapping_adapter'],c['adapter_revision'],out/'adapter_files')
    adapter_name=model.load_adapter(str(adapter_dir.resolve()),set_active=True)
    model.set_active_adapters(adapter_name)
    if not model.active_adapters:raise RuntimeError('Proximity adapter is not active; scoring aborted')
    print('Active proximity adapter:',model.active_adapters)
    model.to(device).eval()
    def encode(texts):
        chunks=[]
        with Progress(len(texts),'Proximity CLS encoding',' papers') as progress,torch.no_grad():
            for start in range(0,len(texts),c['batch_size']):
                texts_batch=[str(t).replace(' [SEP] ',tok.sep_token) for t in texts[start:start+c['batch_size']]]
                batch=tok(texts_batch,padding=True,truncation=True,max_length=c['max_length'],return_tensors='pt',return_token_type_ids=False).to(device)
                chunks.append(model(**batch).last_hidden_state[:,0,:].cpu().numpy());progress.update(len(texts_batch))
        return np.vstack(chunks)
    rows=b.read(out/'corpus.csv');schema=b.load(Path(__file__).with_name('anchors_v2.json'));names=list(schema['categories'])
    if any(not r.get('text','').strip() for r in rows):raise ValueError('Missing corpus text')
    X=encode([r['text'] for r in rows]);A=encode([schema['categories'][n]['anchor_text'] for n in names]);sims=cosine_similarity(X,A)
    b.save(out/'scores.csv',[{'paper_id':r['paper_id'],**{'similarity_'+n:float(sims[i,j]) for j,n in enumerate(names)}} for i,r in enumerate(rows)])
    b.dump(out/'score_manifest.json',{'anchors_hash':b.digest(Path(__file__).with_name('anchors_v2.json')),
        'scores_hash':b.digest(out/'scores.csv'),'corpus_hash':b.digest(out/'corpus.csv'),'config':c,
        'pooling':'cls','adapter':e['proximity_adapter'],'device':device,'active_adapters':str(model.active_adapters),
        'adapter_local_files':{name:b.digest(adapter_dir/name) for name in ['adapter_config.json','pytorch_adapter.bin']},
        'reference':'https://huggingface.co/allenai/specter2/blob/main/README.md'})
    print('Proximity scores frozen. Baseline scores unchanged; embeddings were not mixed.')

def search(scores,g,names,e):
    ids=list(g);actual=[set(g[i]) for i in ids];index={n:i for i,n in enumerate(names)}
    values=np.array([[float(scores[i]['similarity_'+n]) for n in names] for i in ids])
    rank=np.argsort(-values,axis=1,kind='stable');v=np.take_along_axis(values,rank,axis=1)
    y=np.array([[n in s for n in names] for s in actual]);n=len(ids);rr=np.arange(n);rows=[];best=None
    def consider(a,r2,r3,cap):
        nonlocal best
        second=(v[:,0]>0)&(v[:,1]>=a)&(v[:,1]>=r2*v[:,0]) if cap>=2 else np.zeros(n,dtype=bool)
        third=second&(v[:,2]>=a)&(v[:,2]>=r3*v[:,0]) if cap==3 else np.zeros(n,dtype=bool)
        n2=int(second.sum());n3=int(third.sum());c2=int((second&y[rr,rank[:,1]]).sum());c3=int((third&y[rr,rank[:,2]]).sum())
        p2=c2/n2 if n2 else None;p3=c3/n3 if n3 else None
        feasible=(cap<2 or n2>=e['minimum_support'] and p2>=e['secondary_precision_target']) and (cap<3 or n3>=e['minimum_support'] and p3>=e['third_precision_target'])
        pred=np.zeros_like(y);pred[rr,rank[:,0]]=True;pred[rr[second],rank[second,1]]=True;pred[rr[third],rank[third,2]]=True
        tp=(pred&y).sum(axis=1);pc=pred.sum(axis=1);gc=y.sum(axis=1)
        jac=float(np.mean(tp/(pc+gc-tp)));sf=float(np.mean(2*tp/(pc+gc)))
        rec={'absolute':a,'relative_second':r2,'relative_third':r3,'max_labels':cap,'mean_jaccard':jac,'sample_F1':sf,
            'secondary_precision':p2,'secondary_support':n2,'third_precision':p3,'third_support':n3,'feasible':bool(feasible)}
        rows.append(rec)
        key=(jac,sf,a,r2,r3,-cap)
        if feasible and (best is None or key>best[0]):best=(key,rec.copy())
    # Disabled extra-label modes explicitly represent insufficient evidence, not a lowered target.
    consider(1.,1.,1.,1)
    for a in e['absolute_grid']:
        for r2 in e['relative_grid']:
            consider(a,r2,1.,2)
            for r3 in e.get('third_relative_grid',e['relative_grid']):
                if e.get('independent_third_relative',False) or r3>=r2:consider(a,r2,r3,3)
    return best[1],rows

def compare(a):
    root=Path(a.out);e=b.load(root/'experiment.json')
    if (root/'frozen_selection.json').exists():raise ValueError('Selection already frozen; use new directory')
    comparisons=[]
    for candidate in e.get('candidates',['baseline','proximity']):
        folder=root/candidate;_,schema,split=b.context(argparse.Namespace(out=str(folder)));scores=b.checked_scores(folder)
        names=[n for n,v in schema['categories'].items() if v['kind']=='edition']
        # Only development_ids are read for model and parameter selection.
        g=old.labels(a.labels,split['development_ids'],names)
        best,scan=search(scores,g,names,e);b.save(folder/'development_constrained_scan.csv',scan)
        pred=[select(scores[i],names,best) for i in g];m=evaluate_labels(pred,list(g.values()),names)
        b.dump(folder/'development_candidate_result.json',{'parameters':best,'metrics':m,'label_source':a.label_source})
        comparisons.append({'candidate':candidate,'parameters':best,'metrics':m,'scores_hash':b.digest(folder/'scores.csv')})
    # Baseline comes first and wins exact ties. No test labels loaded here.
    winner=max(comparisons,key=lambda r:(r['parameters']['mean_jaccard'],r['parameters']['sample_F1']))
    b.dump(root/'encoding_comparison_development.json',comparisons)
    b.dump(root/'frozen_selection.json',{'rule_version':RULE,'winner':winner,'main_names':names,
        'experiment_hash':b.digest(root/'experiment.json'),'split_hash':b.digest(root/'baseline/split.json'),
        'development_labels_hash':b.digest(Path(a.labels)),'label_source':a.label_source,
        'note':'Selected only on development data. AI/unspecified labels are not independent human gold; empirical constraints may fail on test data.'})
    print('Frozen encoding:',winner['candidate'],'parameters:',winner['parameters'])
    if winner['parameters']['max_labels']<3:print('Extra-label mode not selected. Inspect development_constrained_scan.csv for feasibility; single-label fallback is not evidence that papers are single-discipline.')

def frozen(root):
    e=b.load(root/'experiment.json');f=b.load(root/'frozen_selection.json')
    if f['rule_version']!=RULE or f['experiment_hash']!=b.digest(root/'experiment.json'):raise ValueError('Experiment changed after freezing')
    folder=root/f['winner']['candidate'];b.context(argparse.Namespace(out=str(folder)));scores=b.checked_scores(folder)
    if f['split_hash']!=b.digest(folder/'split.json') or f['winner']['scores_hash']!=b.digest(folder/'scores.csv'):raise ValueError('Frozen candidate changed')
    return e,f,folder,scores

def primary_alignment(top,rule):
    # The single-label fallback uses sentinel thresholds, not calibrated alignment cutoffs.
    return None if rule['max_labels']==1 else top<rule['absolute'] or top<=0


def apply(a):
    root=Path(a.out);e,f,folder,scores=frozen(root)
    if (root/'discipline_assignments.csv').exists():raise ValueError('Assignments already exist')
    rule=f['winner']['parameters'];names=f['main_names'];rows=b.read(folder/'corpus.csv');schema=b.load(Path(__file__).with_name('anchors_v2.json'))
    for r in rows:
        s=scores[r['paper_id']];labs=select(s,names,rule);top=max(float(s['similarity_'+n]) for n in names)
        r.update(disciplines=json.dumps(labs),breadth=len(labs),primary_discipline=labs[0],primary_low_alignment=primary_alignment(top,rule),primary_alignment_assessed=rule['max_labels']>1,
                 mapping_status='single' if len(labs)==1 else 'multiple',encoding_candidate=f['winner']['candidate'])
        for n,v in schema['categories'].items():
            if v['kind']=='collection':r['supplementary_similarity_'+n]=s['similarity_'+n]
    b.save(root/'discipline_assignments.csv',rows)
    scan=[]
    deltas=itertools.product([-.02,0,.02],repeat=3) if rule['max_labels']>1 else [(0,0,0)]
    for da,d2,d3 in deltas:
        r=rule.copy();r.update(absolute=round(min(1.,max(0.,rule['absolute']+da)),6),relative_second=round(min(1.,max(0.,rule['relative_second']+d2)),6),relative_third=round(min(1.,max(0.,rule['relative_third']+d3)),6))
        if r['relative_third']<r['relative_second']:continue
        labs=[select(scores[x['paper_id']],names,r) for x in rows]
        scan.append({**{k:r[k] for k in ['absolute','relative_second','relative_third','max_labels']},
            'threshold_sensitivity_applicable':rule['max_labels']>1,
            'single_rate':sum(len(x)==1 for x in labs)/len(rows),'double_rate':sum(len(x)==2 for x in labs)/len(rows),
            'triple_rate':sum(len(x)==3 for x in labs)/len(rows),
            'changed_label_set_rate':sum(set(x)!=set(json.loads(row['disciplines'])) for x,row in zip(labs,rows))/len(rows)})
    b.save(root/'mapping_sensitivity_constrained.csv',scan)
    summary={'N':len(rows),'encoding_candidate':f['winner']['candidate'],'breadth_counts':{str(k):sum(x['breadth']==k for x in rows) for k in [1,2,3]},'primary_low_alignment_count':sum(x['primary_low_alignment'] is True for x in rows) if rule['max_labels']>1 else None,'primary_alignment_assessed':rule['max_labels']>1,'threshold_sensitivity_applicable':rule['max_labels']>1,'labels_source':f['label_source']}
    b.dump(root/'mapping_summary_constrained.json',summary);print(summary)

def evaluate(a):
    root=Path(a.out);e,f,folder,scores=frozen(root);target=root/'test_reference_evaluation.json'
    if target.exists():raise ValueError('Test evaluation already frozen; do not reuse for tuning')
    split=b.load(folder/'split.json');g=old.labels(a.labels,split['test_ids'],f['main_names'])
    pred=[select(scores[i],f['main_names'],f['winner']['parameters']) for i in g]
    m=evaluate_labels(pred,list(g.values()),f['main_names'])
    m.update(test_n=len(g),label_source=a.label_source,labels_hash=b.digest(Path(a.labels)),frozen_selection_hash=b.digest(root/'frozen_selection.json'),
             note='Previously viewed test reused only for exploratory comparison; AI labels are not independent human validation. Development precision targets are not test guarantees.')
    b.dump(target,m);print('Test reference comparison saved; second precision:',m['secondary_label_precision'],'third precision:',m['third_label_precision'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['setup','score','compare','apply','evaluate']);p.add_argument('--out',required=True);p.add_argument('--source');p.add_argument('--labels')
    p.add_argument('--p2',type=float,default=.8);p.add_argument('--p3',type=float,default=.8);p.add_argument('--min-support',type=int,default=10)
    p.add_argument('--label-source',choices=['ai_assisted','human_confirmed','unspecified'],default='unspecified');a=p.parse_args()
    if a.stage=='setup' and (not a.source or not 0<a.p2<=1 or not 0<a.p3<=1 or a.min_support<1):p.error('setup requires source, precision targets in (0,1], support >=1')
    if a.stage in ['compare','evaluate'] and not a.labels:p.error('--labels required')
    globals()[a.stage](a)
if __name__=='__main__':main()
