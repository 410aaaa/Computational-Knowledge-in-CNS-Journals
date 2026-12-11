"""Independent per-discipline calibration. Development-only nested CV; fresh test required for final apply."""
import argparse,collections,json,shutil
from pathlib import Path
import numpy as np
import q2_validated as b
import q2_score_calibration as base
import q2_human_validation as h

VERSION='independent_per_discipline_thresholds_v1'
def fresh(p):
    if p.exists():raise ValueError(f'Already exists; use a new experiment: {p}')
def setup(a):
    out=Path(a.out);fresh(out);src=Path(a.source)
    p,s,rows,X=base.context(src)
    base.label_file(src/'development_adjudication.csv',s['development_ids'],p['main_names'])
    out.mkdir(parents=True)
    for name in ['corpus.csv','split.json','development_adjudication.csv','protocol.json']:
        shutil.copy2(src/name,out/name)
    for name in p['candidates']:
        (out/name).mkdir()
        for file in ['scores.csv','score_manifest.json']:shutil.copy2(src/name/file,out/name/file)
    b.dump(out/'independent_protocol.json',dict(version=VERSION,input_protocol_hash=b.digest(out/'protocol.json'),
      main_names=p['main_names'],candidates=p['candidates'],C_grid=p['C_grid'],seed=p['seed'],
      outer_folds=p['outer_folds'],inner_folds=p['inner_folds'],
      raw_grid=[i/50 for i in range(-50,51)],learned_grid=[i/50 for i in range(1,50)],
      max_labels=3,threshold_objective=getattr(a,'threshold_objective','binary_macro_F1'),selection_objective='mean_jaccard',
      supported_labels_only_fallback=True,
      decision='Each category passes its own absolute threshold independently. No primary-relative gates or global two-label mode. If zero pass, use highest-scored supported class and flag; if more than three pass, retain highest normalized margins and flag.',
      precision_policy='0.8 and support 10 are assessment references, not hard gates that disable whole label ranks. No accuracy guarantee; inspect outer CV and independent test.',
      source=str(src.resolve()),label_source='user_reported_expert_confirmed_development_with_prior_AI_assistance'))
    print('Prepared independent-label experiment. No test labels read.')
def context(out):
    p=b.load(out/'independent_protocol.json')
    if p['version']!=VERSION or p['input_protocol_hash']!=b.digest(out/'protocol.json'):raise ValueError('Protocol changed')
    _,s,rows,X=base.context(out)
    return p,s,rows,X
def calibrate(values,Y,p,family):
    grid=p['raw_grid' if family=='raw' else 'learned_grid'];thresholds=[];detail=[]
    for j,name in enumerate(p['main_names']):
        actual=Y[:,j].astype(bool);support=int(actual.sum())
        if not support:
            thresholds.append(1.000001)
            detail.append(dict(discipline=name,threshold=1.000001,gold_support=0,status='no_positive_development_examples',
                               precision=None,recall=None,F1=None,binary_macro_F1=None,predicted_support=0))
            continue
        choices=[]
        for t in grid:
            pred=values[:,j]>=t;tp=int((pred&actual).sum());fp=int((pred&~actual).sum());fn=support-tp
            precision=tp/(tp+fp) if tp+fp else None
            tn=len(actual)-tp-fp-fn
            positive_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0
            negative_f1=2*tn/(2*tn+fp+fn) if 2*tn+fp+fn else 0
            balanced_f1=(positive_f1+negative_f1)/2 if support<len(actual) else positive_f1
            choices.append(dict(discipline=name,threshold=t,gold_support=support,
              predicted_support=int(pred.sum()),precision=precision,recall=tp/support,
              F1=positive_f1,binary_macro_F1=balanced_f1,status='calibrated'))
        objective='binary_macro_F1' if p.get('threshold_objective')=='binary_macro_F1' else 'F1'
        best=max(choices,key=lambda r:(r[objective],r['F1'],r['precision'] if r['precision'] is not None else -1,r['threshold']))
        thresholds.append(best['threshold']);detail.append(best)
    return thresholds,detail
def predict(values,names,thresholds):
    thresholds=np.array(thresholds);supported=np.flatnonzero(thresholds<=1)
    if not len(supported):raise ValueError('No supported classes')
    labels=[];statuses=[];passed=[]
    for row in values:
        hits=[int(i) for i in np.flatnonzero(row>=thresholds)]
        order=sorted(hits,key=lambda j:(-(row[j]-thresholds[j])/max(1e-12,1-thresholds[j]),j))
        if not order:
            order=[int(supported[np.argmax(row[supported])])];status='fallback_no_threshold_passed'
        elif len(order)>3:status='overflow_more_than_three'
        else:status='threshold_supported'
        labels.append([names[j] for j in order[:3]]);statuses.append(status);passed.append([names[j] for j in hits])
    return labels,statuses,passed
def fit_spec(spec,X,Y,indices,seed):
    return base.fit_model(X[spec['candidate']][indices],Y[indices],spec['C'],seed) if spec['family']=='learned' else None
def values_for(spec,model,X,indices):
    v=X[spec['candidate']][indices]
    return base.predict_model(model,v) if model else v
def inner(indices,groups,X,Y,p,seed,verbose=False):
    candidates=[];split=base.folds(indices,groups,p['inner_folds'],seed)
    for name in p['candidates']:
        for C in [None]+p['C_grid']:
            family='raw' if C is None else 'learned'
            if family=='raw':values=X[name][indices]
            else:
                oof=np.empty_like(Y,dtype=float)
                for train,valid in split:
                    model=base.fit_model(X[name][train],Y[train],C,seed)
                    oof[valid]=base.predict_model(model,X[name][valid])
                values=oof[indices]
            thresholds,detail=calibrate(values,Y[indices],p,family)
            pred,status,_=predict(values,p['main_names'],thresholds)
            actual=[[n for n,flag in zip(p['main_names'],r) if flag] for r in Y[indices]]
            m=h.report(pred,actual,p['main_names'])
            candidates.append(dict(candidate=name,family=family,C=C,thresholds=thresholds,
              threshold_details=detail,selection_metrics={k:m[k] for k in ['mean_jaccard','sample_F1','macro_F1']},
              fallback_count=status.count('fallback_no_threshold_passed'),overflow_count=status.count('overflow_more_than_three')))
        if verbose:print('  independent thresholds completed:',name,flush=True)
    return max(candidates,key=lambda r:(r['selection_metrics']['mean_jaccard'],
       r['selection_metrics']['macro_F1'],r['selection_metrics']['sample_F1'],
       r['family']=='raw',-(r['C'] or 0))),candidates
def cv(a):
    out=Path(a.out);fresh(out/'independent_nested_cv.json');p,s,rows,mat=context(out)
    gold=base.label_file(out/'development_adjudication.csv',s['development_ids'],p['main_names'])
    ids=list(gold);pos={r['paper_id']:i for i,r in enumerate(rows)};idx=np.arange(len(ids))
    X={k:v[[pos[i] for i in ids]] for k,v in mat.items()}
    Y=np.array([[n in gold[i] for n in p['main_names']] for i in ids],int)
    groupmap={r['paper_id']:k for k,g in enumerate(h.groups(rows)) for r in g}
    groups=[groupmap[i] for i in ids];oof=[None]*len(ids);status=[None]*len(ids);audit=[];folds=[]
    for number,(train,valid) in enumerate(base.folds(idx,groups,p['outer_folds'],p['seed']),1):
        print(f'Outer fold {number}/{p["outer_folds"]}: train={len(train)}, held-out={len(valid)}',flush=True)
        spec,scan=inner(train,groups,X,Y,p,p['seed']+number,True)
        model=fit_spec(spec,X,Y,train,p['seed'])
        pred,st,passed=predict(values_for(spec,model,X,valid),p['main_names'],spec['thresholds'])
        for i,l,z,pa in zip(valid,pred,st,passed):
            oof[i]=l;status[i]=z
            audit.append(dict(paper_id=ids[i],outer_fold=number,gold_disciplines=json.dumps(gold[ids[i]],ensure_ascii=False),
              predicted_disciplines=json.dumps(l,ensure_ascii=False),threshold_passed=json.dumps(pa,ensure_ascii=False),
              mapping_status=z,exact_match=int(set(l)==set(gold[ids[i]]))))
        m=h.report(pred,[gold[ids[i]] for i in valid],p['main_names'])
        folds.append(dict(fold=number,training_ids=[ids[i] for i in train],validation_ids=[ids[i] for i in valid],
          specification=spec,metrics=m,selection_candidates=scan))
        print('  held-out Jaccard:',round(m['mean_jaccard'],4),'triple predictions:',sum(len(z)==3 for z in pred),flush=True)
    metrics=h.report(oof,list(gold.values()),p['main_names'])
    print('Selecting final model/thresholds with development inner OOF only...',flush=True)
    spec,scan=inner(idx,groups,X,Y,p,p['seed']+1000,True)
    from q2_third_label_recalibration import triple_metrics
    summary=dict(protocol_hash=b.digest(out/'independent_protocol.json'),development_n=len(ids),
      nested_metrics=metrics,triple_metrics=triple_metrics(oof,list(gold.values())),
      status_counts=dict(collections.Counter(status)),outer_folds=folds,
      final_specification=spec,final_inner_candidates=scan,
      note='All outer predictions exclude their labels from preprocessing, head fitting and threshold selection. Final inner metrics are selection fits, not independent test performance.')
    b.dump(out/'independent_nested_cv.json',summary);b.save(out/'independent_development_oof.csv',audit)
    b.save(out/'independent_thresholds.csv',spec['threshold_details'])
    print('Nested CV:',{k:metrics[k] for k in ['micro_precision','micro_recall','micro_F1','macro_F1','mean_jaccard','exact_match']})
    print('Triple recognition:',summary['triple_metrics'])
    print('Final model:',{k:spec[k] for k in ['candidate','family','C','thresholds']})
def freeze(a):
    out=Path(a.out);fresh(out/'independent_frozen_model.json');p,s,rows,X=context(out)
    result=b.load(out/'independent_nested_cv.json')
    if result['protocol_hash']!=b.digest(out/'independent_protocol.json'):raise ValueError('CV protocol changed')
    gold=base.label_file(out/'development_adjudication.csv',s['development_ids'],p['main_names'])
    pos={r['paper_id']:i for i,r in enumerate(rows)};idx=np.array([pos[i] for i in gold])
    Y=np.zeros((len(rows),len(p['main_names'])),int)
    for i,labs in gold.items():Y[pos[i]]=[n in labs for n in p['main_names']]
    spec=result['final_specification'];model=fit_spec(spec,X,Y,idx,p['seed'])
    b.dump(out/'independent_frozen_model.json',dict(protocol_hash=b.digest(out/'independent_protocol.json'),
      cv_hash=b.digest(out/'independent_nested_cv.json'),specification=spec,model=model,
      note='Independent per-label thresholds. No global max_labels=2 switch. Model scores are not guaranteed calibrated probabilities.'))
    print('Frozen independent per-label model; final test has not been used.')
def frozen(out):
    p,s,rows,X=context(out);f=b.load(out/'independent_frozen_model.json')
    if f['protocol_hash']!=b.digest(out/'independent_protocol.json') or f['cv_hash']!=b.digest(out/'independent_nested_cv.json'):raise ValueError('Frozen experiment changed')
    values=values_for(f['specification'],f['model'],X,np.arange(len(rows)))
    return p,s,rows,values,f
def prepare_test(a):
    out=Path(a.out);fresh(out/'fresh_test_split.json');fresh(out/'final_test_adjudication.csv')
    p,s,rows,values,f=frozen(out)
    excluded=set(s.get('development_ids',[])+s.get('test_ids',[])+s.get('excluded_prior_ids',[]))
    for file in a.exclude_split:
        z=b.load(Path(file))
        for key in ['development_ids','test_ids','excluded_prior_ids','excluded_ids']:excluded.update(z.get(key,[]))
    import random
    rng=random.Random(p['seed']+2000);pool=[]
    for g in h.groups(rows):
        if not any(r['paper_id'] in excluded for r in g):pool.append(rng.choice(sorted(g,key=lambda r:r['paper_id'])))
    if len(pool)<a.test_n:raise ValueError('Not enough unused duplicate groups')
    sample=h.stratified(pool,a.test_n,rng,lambda r:r['Publication Year'])
    b.save(out/'final_test_adjudication.csv',[dict({k:r.get(k,'') for k in ['paper_id','Article Title','Abstract','text','Publication Year']},
      gold_disciplines='',reviewer_id='',evidence='') for r in sample])
    b.dump(out/'fresh_test_split.json',dict(test_ids=[r['paper_id'] for r in sample],excluded_ids=sorted(excluded),
      frozen_model_hash=b.digest(out/'independent_frozen_model.json'),eligible_groups=len(pool),seed=p['seed']+2000,
      note='Internal year-stratified held-out reference; known prior IDs and entire duplicate groups excluded. Not external validation.'))
    print('Prepared',len(sample),'new test records. Expert labels are required before evaluate and final apply.')
def evaluate(a):
    out=Path(a.out);fresh(out/'independent_test_evaluation.json');p,s,rows,values,f=frozen(out)
    split=b.load(out/'fresh_test_split.json')
    if split['frozen_model_hash']!=b.digest(out/'independent_frozen_model.json'):raise ValueError('Model changed after sampling')
    gold=base.label_file(out/'final_test_adjudication.csv',split['test_ids'],p['main_names'])
    pos={r['paper_id']:i for i,r in enumerate(rows)}
    pred,st,_=predict(values[[pos[i] for i in gold]],p['main_names'],f['specification']['thresholds'])
    m=h.report(pred,list(gold.values()),p['main_names'])
    from q2_third_label_recalibration import triple_metrics
    m.update(triple_metrics=triple_metrics(pred,list(gold.values())),status_counts=dict(collections.Counter(st)),
      labels_hash=b.digest(out/'final_test_adjudication.csv'),test_split_hash=b.digest(out/'fresh_test_split.json'),
      frozen_model_hash=b.digest(out/'independent_frozen_model.json'),
      label_source='user_supplied_expert_reference; identity and independent review not verified')
    if (out/'historical_test_reuse_notice.json').exists():
        m.update(reference_type='historical_reference_replay',
          note='Previously viewed expert labels reused for historical rerun; not a new blinded independent validation.')
    else:m['reference_type']='heldout_expert_reference_process_to_be_documented'
    b.dump(out/'independent_test_evaluation.json',m)
    print('Reference evaluation ('+m['reference_type']+'):',{k:m[k] for k in ['micro_F1','macro_F1','mean_jaccard','exact_match']})
def apply(a):
    out=Path(a.out);p,s,rows,values,f=frozen(out)
    m=b.load(out/'independent_test_evaluation.json')
    for name,key in [('final_test_adjudication.csv','labels_hash'),('fresh_test_split.json','test_split_hash'),('independent_frozen_model.json','frozen_model_hash')]:
        if b.digest(out/name)!=m[key]:raise ValueError('Test or model changed')
    fresh(out/'independent_selected_publications.csv')
    pred,status,passed=predict(values,p['main_names'],f['specification']['thresholds'])
    years=collections.defaultdict(list)
    for r,l,z,pa,v in zip(rows,pred,status,passed,values):
        r.update(disciplines=json.dumps(l,ensure_ascii=False),breadth=len(l),primary_discipline=l[0],
          mapping_status=z,threshold_passed_disciplines=json.dumps(pa,ensure_ascii=False),needs_review=int(z!='threshold_supported'),
          label_source='frozen_independent_per_discipline_model_prediction')
        for j,n in enumerate(p['main_names']):r['mapping_score_'+n]=float(v[j])
        years[r['Publication Year']].append(r)
    def counts(year,z):
        n=len(z);c=collections.Counter(r['breadth'] for r in z)
        return dict(year=year,N=n,single=c[1],double=c[2],triple=c[3],interdisciplinary_share=(c[2]+c[3])/n)
    b.save(out/'independent_selected_publications.csv',rows)
    annual=[counts(y,z) for y,z in sorted(years.items())];b.save(out/'independent_annual.csv',annual)
    summary=dict(**counts('ALL',rows),status_counts=dict(collections.Counter(status)),test_metrics=m,
      note='Full-corpus model predictions, not paper-by-paper established truth. Threshold fallback and truncation are flagged; unsupported categories cannot be validated.')
    b.dump(out/'independent_summary.json',summary);print('Full corpus:',{k:v for k,v in summary.items() if k not in ['test_metrics']})
def report(a):
    out=Path(a.out);p,s,rows,X=context(out);cv=b.load(out/'independent_nested_cv.json')
    if cv['protocol_hash']!=b.digest(out/'independent_protocol.json'):raise ValueError('CV protocol changed')
    audit=b.read(out/'independent_development_oof.csv')
    gold=base.label_file(out/'development_adjudication.csv',s['development_ids'],p['main_names'])
    if len(audit)!=len(gold) or {r['paper_id'] for r in audit}!=set(gold):raise ValueError('OOF IDs mismatch')
    pred=[json.loads(r['predicted_disciplines']) for r in audit]
    actual=[gold[r['paper_id']] for r in audit]
    m=h.report(pred,actual,p['main_names'])
    if any(abs(m[k]-cv['nested_metrics'][k])>1e-10 for k in ['micro_precision','micro_recall','micro_F1','macro_F1','mean_jaccard','exact_match']):raise ValueError('OOF metrics mismatch')
    tri=cv['triple_metrics'];spec=cv['final_specification']
    path=out/'independent_discipline_validation.md'
    lines=['# Independent disciplinary classification: development validation','',
      'Each category has an independent threshold. There are no second/third relative gates or globally disabled third-label positions. Label counts depend on publication scores and category thresholds.',
      'These are model predictions, not established article-level truth. Development CV is internal validation and cannot replace an independent test.','',
      '## Internal nested cross-validation','',
      '|Metric|Value|','|---|---:|']
    lines += [f'|{k}|{m[k]:.4f}|' for k in ['micro_precision','micro_recall','micro_F1','macro_F1','mean_jaccard','exact_match']]
    lines += ['',f'Reference triple-label papers: {tri["reference_triple_count"]}; predicted OOF triple-label papers: {tri["predicted_triple_count"]}.',
      f'Triple detection Precision={tri["triple_detection_precision"]}, Recall={tri["triple_detection_recall"]}; exact triple-set precision={tri["triple_set_exact_precision"]}.',
      'Producing three labels does not establish correctness. Check false positives and false negatives separately; overall Micro F1 does not validate triple-label detection.','',
      '## Per-category outer-fold evaluation','',
      '|Discipline|Reference support|Predicted support|Precision|Recall|F1|','|---|---:|---:|---:|---:|---:|']
    fmt=lambda v:'undefined' if v is None else f'{v:.4f}'
    for n in p['main_names']:
        z=m['per_class'][n]
        lines.append(f'|{n}|{z["gold_support"]}|{z["predicted_support"]}|{fmt(z["precision"])}|{fmt(z["recall"])}|{fmt(z["F1"])}|')
    lines += ['', '## Frozen candidate and constraints','',
      f'Candidate={spec["candidate"]}; scoring family={spec["family"]}; C={spec["C"]}.',
      f'Threshold objective={p["threshold_objective"]}; one threshold per category. Final thresholds use development inner OOF predictions; selection metrics do not replace outer-fold evaluation.',
      'binary_macro_F1 averages positive and negative class F1; per_label_F1 uses the positive class only. Different objectives require separate experiments.',
      'If none pass, assign the highest-scoring supported category and flag fallback. If more than three pass, retain the top three normalized threshold margins and flag overflow. These records require review.',
      'Categories without positive development examples are disabled and unvalidated; this does not show that the corpus lacks such publications.',
      'An 80% precision target and ten predicted examples no longer disable an output position. Do not reuse the previous threshold-policy description.','',
      '## Reference evaluation and full-corpus output','']
    if (out/'independent_test_evaluation.json').exists():
        t=b.load(out/'independent_test_evaluation.json')
        for file,key in [('final_test_adjudication.csv','labels_hash'),('fresh_test_split.json','test_split_hash'),('independent_frozen_model.json','frozen_model_hash')]:
            if b.digest(out/file)!=t[key]:raise ValueError('Independent test inputs changed')
        lines.append('Historical reference labels were re-evaluated; this is not a new independent blinded test.' if t.get('reference_type')=='historical_reference_replay' else 'Reference evaluation completed; disclose independence according to the actual annotation process.')
        lines.extend(f'- {k}: {t[k]:.4f}' for k in ['micro_F1','macro_F1','mean_jaccard','exact_match'])
    else:lines.append('Independent test labels and evaluation are incomplete. apply refuses full-corpus classification; development performance is not an independent test.')
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
    print('Report:',path)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['setup','cv','freeze','prepare-test','evaluate','apply','report'])
    p.add_argument('--out',required=True);p.add_argument('--threshold-objective',choices=['binary_macro_F1','per_label_F1'],default='binary_macro_F1');p.add_argument('--source');p.add_argument('--test-n',type=int,default=200);p.add_argument('--exclude-split',action='append',default=[])
    a=p.parse_args()
    if a.stage=='setup' and not a.source:p.error('setup requires --source')
    if a.test_n<1:p.error('--test-n must be positive')
    globals()[a.stage.replace('-','_')](a)
if __name__=='__main__':main()

