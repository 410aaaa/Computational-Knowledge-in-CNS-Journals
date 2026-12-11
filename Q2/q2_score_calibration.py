"""Fixed-anchor Q2: nested development CV, regularized score models, frozen fresh-test evaluation."""
import argparse,collections,json,random,shutil
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
import q2_validated as b
import q2_human_validation as h
import q2_encoding_compare as q

VERSION='fixed_anchor_nested_score_model_v1'


def fresh(path):
    if path.exists():raise ValueError(f'Output exists, do not overwrite: {path}')


def label_file(path,expected,names):
    g=b.gold(path,expected,names)
    if any(not 1<=len(x)<=3 for x in g.values()):raise ValueError('gold_disciplines must contain 1--3 valid main labels')
    return g


def setup(a):
    out=Path(a.out);source=Path(a.source);score_root=Path(a.scores_root)
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new empty experiment directory')
    _,schema,split=b.context(argparse.Namespace(out=str(source)))
    names=[n for n,v in schema['categories'].items() if v['kind']=='edition']
    label_path=Path(a.development_labels) if getattr(a,'development_labels',None) else source/'development_adjudication.csv'
    reviewed=getattr(a,'recalibrate_third_label',False)
    if reviewed:
        if not getattr(a,'development_labels',None):raise ValueError('Third-label recalibration requires --development-labels with expert-confirmed development records')
        from q2_third_label_recalibration import validate_review
        validate_review(label_path,split['development_ids'],names)
    else:label_file(label_path,split['development_ids'],names)
    manifests={}
    for candidate in ['baseline','proximity','query_proximity']:
        folder=score_root/candidate;b.context(argparse.Namespace(out=str(folder)));b.checked_scores(folder)
        m=b.load(folder/'score_manifest.json')
        if m['corpus_hash']!=split['corpus_hash']:raise ValueError('Score candidates require identical corpus')
        manifests[candidate]=m
    out.mkdir(parents=True,exist_ok=True)
    for file in ['corpus.csv','split.json']:shutil.copy2(source/file,out/file)
    shutil.copy2(label_path,out/'development_adjudication.csv')
    for candidate in manifests:
        folder=out/candidate;folder.mkdir()
        for file in ['scores.csv','score_manifest.json']:shutil.copy2(score_root/candidate/file,folder/file)
    b.dump(out/'protocol.json',dict(version=VERSION,main_names=names,seed=a.seed,outer_folds=a.folds,inner_folds=a.folds,
        candidates=list(manifests),require_three_label_rule=False,prefer_three_label_rule=getattr(a,'enable_three_labels',False),C_grid=[.1,1.,10.],secondary_precision_target=.8,third_precision_target=.8,minimum_support=10,
        raw_absolute_grid=[i/100 for i in range(50,101)],raw_relative_grid=[i/100 for i in range(90,101)],
        learned_absolute_grid=[i/50 for i in range(51)],learned_relative_grid=[i/20 for i in range(10,21)],
        corpus_hash=b.digest(out/'corpus.csv'),split_hash=b.digest(out/'split.json'),
        labels_hash=b.digest(out/'development_adjudication.csv'),anchors_hash=b.digest(Path(__file__).with_name('anchors_v2.json')),
        candidate_hashes={n:b.digest(out/n/'scores.csv') for n in manifests},source=str(source.resolve()),
        label_source='user_reported_human_confirmed_final_adjudication_with_prior_AI_assistance',
        note='7 similarity features -> 7 independent L2 logistic heads. This is supervised multi-label score modelling, not merely raw cosine or guaranteed probability calibration. No old test labels copied or read. Inner OOF scores tune model/thresholds; outer held-out folds evaluate the complete selection procedure.'))
    if reviewed:
        p=b.load(out/'protocol.json')
        p.update(prefer_three_label_rule=True,require_three_label_rule=False,
            independent_third_relative=True,third_rule_search_version='independent_top1_relative_v2',
            raw_third_relative_grid=[i/20 for i in range(10,21)],
            learned_third_relative_grid=[i/20 for i in range(21)],
            development_review_source=str(label_path.resolve()),
            label_source='user_reported_expert_confirmed_development_with_prior_AI_assistance',
            development_review_note='All expert_confirmed flags checked; identity and independence are not verified. Test labels never used for calibration. Second/third relative gates are independently searched against top1; shared absolute gate and precision/support targets unchanged.')
        b.dump(out/'protocol.json',p)
    print('Prepared new experiment. Reused three frozen score matrices. Copied development labels only; old test labels not read.')
    if reviewed:print('Independent third-label calibration enabled. Precision targets remain 0.8; minimum predicted support remains 10. No three-label output is guaranteed.')


def context(out):
    p=b.load(out/'protocol.json');s=b.load(out/'split.json')
    checks=[(out/'corpus.csv',p['corpus_hash']),(out/'split.json',p['split_hash']),
            (out/'development_adjudication.csv',p['labels_hash']),(Path(__file__).with_name('anchors_v2.json'),p['anchors_hash'])]
    for path,digest in checks:
        if b.digest(path)!=digest:raise ValueError(f'Frozen input changed: {path.name}')
    if p['version']!=VERSION:raise ValueError('Unsupported protocol')
    corpus=b.read(out/'corpus.csv');ids=[r['paper_id'] for r in corpus];scores={}
    for n,digest in p['candidate_hashes'].items():
        folder=out/n;m=b.load(folder/'score_manifest.json')
        if b.digest(folder/'scores.csv')!=digest or m['scores_hash']!=digest or m['corpus_hash']!=p['corpus_hash'] or m['anchors_hash']!=p['anchors_hash']:raise ValueError('Candidate provenance changed')
        table=b.read(folder/'scores.csv');mapping={r['paper_id']:r for r in table}
        if len(mapping)!=len(table) or set(mapping)!=set(ids):raise ValueError('Candidate score IDs mismatch')
        matrix=np.array([[float(mapping[i]['similarity_'+k]) for k in p['main_names']] for i in ids])
        if not np.isfinite(matrix).all() or np.abs(matrix).max()>1.00001:raise ValueError('Invalid similarity')
        scores[n]=matrix
    return p,s,corpus,scores


def folds(indices,group_ids,k,seed):
    groups=collections.defaultdict(list)
    for i in indices:groups[group_ids[i]].append(i)
    if len(groups)<k:raise ValueError('Too few independent groups for cross-validation')
    items=list(groups.values());random.Random(seed).shuffle(items);items.sort(key=len,reverse=True)
    bins=[[] for _ in range(k)]
    for group in items:bins[min(range(k),key=lambda j:len(bins[j]))].extend(group)
    universe=set(indices)
    return [(np.array(sorted(universe-set(v)),dtype=int),np.array(sorted(v),dtype=int)) for v in bins]


def fit_model(X,Y,C,seed):
    mean=X.mean(axis=0);scale=X.std(axis=0);scale[scale<1e-8]=1.
    Z=(X-mean)/scale;heads=[]
    for j in range(Y.shape[1]):
        y=Y[:,j];support=int(y.sum())
        if support in [0,len(y)]:heads.append(dict(constant=(support+1)/(len(y)+2),positive_support=support,training_n=len(y)))
        else:
            model=LogisticRegression(C=C,solver='lbfgs',max_iter=2000,random_state=seed)
            model.fit(Z,y);heads.append(dict(coef=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),positive_support=support,training_n=len(y)))
    return dict(mean=mean.tolist(),scale=scale.tolist(),heads=heads,C=C,
                note='Sigmoid outputs are model scores. Small-sample probability reliability is not established. Single-class training folds use Laplace-smoothed prevalence.')


def predict_model(model,X):
    Z=(X-np.array(model['mean']))/np.array(model['scale']);pred=[]
    for head in model['heads']:
        if 'constant' in head:pred.append(np.full(len(X),head['constant']))
        else:
            z=Z@np.array(head['coef'])+head['intercept'];pred.append(1/(1+np.exp(-np.clip(z,-700,700))))
    return np.array(pred).T


def predictions(values,names,rule):
    return [q.select({'similarity_'+name:float(row[j]) for j,name in enumerate(names)},names,rule) for row in values]


def search(values,Y,names,p,family):
    ids=[str(i) for i in range(len(values))]
    scores={i:{'similarity_'+n:float(values[k,j]) for j,n in enumerate(names)} for k,i in enumerate(ids)}
    gold={i:[n for j,n in enumerate(names) if Y[k,j]] for k,i in enumerate(ids)}
    e={k:p[k] for k in ['secondary_precision_target','third_precision_target','minimum_support']}
    e.update(absolute_grid=p['raw_absolute_grid' if family=='raw' else 'learned_absolute_grid'],relative_grid=p['raw_relative_grid' if family=='raw' else 'learned_relative_grid'])
    if p.get('independent_third_relative',False):
        e.update(independent_third_relative=True,third_relative_grid=p[family+'_third_relative_grid'])
    best,scan=q.search(scores,gold,names,e)
    strict=p.get('require_three_label_rule',False);prefer=p.get('prefer_three_label_rule',False)
    if not strict and not prefer:return best
    three=[r for r in scan if r['max_labels']==3]
    eligible=[r for r in three if r['feasible']]
    if eligible:
        selected=max(eligible,key=lambda r:(r['mean_jaccard'],r['sample_F1'],r['absolute'],r['relative_second'],r['relative_third'])).copy()
    elif strict:return None
    else:selected=best.copy()
    second_ok=[r for r in three if r['secondary_support']>=p['minimum_support'] and r['secondary_precision']>=p['secondary_precision_target']]
    joint_support=[r for r in second_ok if r['third_support']>=p['minimum_support']]
    selected['three_label_diagnostics']={
        'search_version':p.get('third_rule_search_version','ordered_relative_v1'),
        'relative_reference':'top1',
        'independent_third_relative':p.get('independent_third_relative',False),
        'precision_target':p['third_precision_target'],'minimum_support':p['minimum_support'],
        'third_rules_evaluated':len(three),
        'feasible_three_rules':len(eligible),
        'reference_triple_count':int((Y.sum(axis=1)==3).sum()),
        'maximum_third_support_when_second_precision_met':max((r['third_support'] for r in second_ok),default=0),
        'best_third_precision_at_required_support_and_second_precision':max((r['third_precision'] for r in joint_support),default=None),
        'status':'supported_three_label_rule' if eligible else 'unsupported_three_label_rule_fallback',
        'note':'No precision targets were lowered. Fallback does not mean three-discipline papers do not exist.'}
    return selected



def selection_key(spec):
    r=spec['rule']
    if r is None:return (-float('inf'),-float('inf'),False,0)
    return (r['mean_jaccard'],r['sample_F1'],spec['family']=='raw',-spec.get('C',0))


def inner_select(indices,groups,X,Y,p,seed,verbose=False):
    split=folds(indices,groups,p['inner_folds'],seed);results=[]
    for candidate in p['candidates']:
        values=X[candidate][indices]
        results.append(dict(candidate=candidate,family='raw',rule=search(values,Y[indices],p['main_names'],p,'raw')))
        for C in p['C_grid']:
            oof=np.empty((len(Y),Y.shape[1]))
            for train,valid in split:
                model=fit_model(X[candidate][train],Y[train],C,seed)
                oof[valid]=predict_model(model,X[candidate][valid])
            results.append(dict(candidate=candidate,family='learned',C=C,rule=search(oof[indices],Y[indices],p['main_names'],p,'learned')))
        if verbose:print('  inner candidates completed:',candidate,flush=True)
    feasible=[r for r in results if r['rule'] is not None]
    def choose(pool):
        if p.get('prefer_three_label_rule',False):
            three=[r for r in pool if r['rule']['max_labels']==3]
            if three:pool=three
        return max(pool,key=selection_key,default=None)
    winners={f:choose([r for r in feasible if r['family']==f]) for f in ['raw','learned']}
    winners['selected']=choose(feasible)
    return winners,results


def cv(a):
    out=Path(a.out);fresh(out/'nested_cv_results.json');p,s,rows,matrices=context(out)
    names=p['main_names'];g=label_file(out/'development_adjudication.csv',s['development_ids'],names)
    byid={r['paper_id']:i for i,r in enumerate(rows)};ids=list(g);lookup={r['paper_id']:r for r in rows}
    X={k:v[[byid[i] for i in ids]] for k,v in matrices.items()};Y=np.array([[n in g[i] for n in names] for i in ids],dtype=int)
    groupmap={r['paper_id']:k for k,group in enumerate(h.groups(rows)) for r in group}
    groupids=[groupmap[i] for i in ids];indices=np.arange(len(ids));outer=folds(indices,groupids,p['outer_folds'],p['seed'])
    predictions_by_family={f:[None]*len(ids) for f in ['raw','learned','selected']};foldreports=[];audits=[];third_training_scans=[]
    for number,(train,valid) in enumerate(outer,1):
        print(f'Outer fold {number}/{len(outer)}: train={len(train)}, held-out={len(valid)}',flush=True)
        winners,inner_results=inner_select(train,groupids,X,Y,p,p['seed']+number,verbose=True);result={}
        if p.get('independent_third_relative',False):third_training_scans.append(inner_results)
        if winners['selected'] is None:
            b.dump(out/'three_label_infeasibility.json',dict(stage='outer_training_fold',fold=number,protocol_hash=b.digest(out/'protocol.json'),candidates=inner_results,note='No three-label rule meets unchanged precision/support constraints on inner OOF predictions. No frozen model or test evaluation produced.'))
            raise ValueError('No feasible three-label rule in this training fold. See three_label_infeasibility.json; precision targets were not lowered.')
        for family,spec in winners.items():
            if spec is None:
                result[family]={'available':False,'reason':'No feasible rule under this protocol'}
                continue
            model=fit_model(X[spec['candidate']][train],Y[train],spec['C'],p['seed']) if spec['family']=='learned' else None
            values=predict_model(model,X[spec['candidate']][valid]) if model else X[spec['candidate']][valid]
            pred=predictions(values,names,spec['rule'])
            for i,label in zip(valid,pred):predictions_by_family[family][i]=label
            result[family]=dict(spec=spec,metrics=h.report(pred,[g[ids[i]] for i in valid],names),
                 constant_head_labels=[names[j] for j,z in enumerate(model['heads']) if 'constant' in z] if model else [])
        foldreports.append(dict(fold=number,training_ids=[ids[i] for i in train],validation_ids=[ids[i] for i in valid],results=result))
        for i in valid:audits.append(dict(paper_id=ids[i],outer_fold=number,gold_disciplines=json.dumps(g[ids[i]]),**{f+'_predictions':json.dumps(predictions_by_family[f][i]) for f in predictions_by_family}))
        if p.get('prefer_three_label_rule',False) and winners['selected']['rule']['max_labels']<3:
            print('  Third-label evidence insufficient in this training fold; continued with max_labels=',winners['selected']['rule']['max_labels'],flush=True)
        print('  held-out selected Jaccard:',round(result['selected']['metrics']['mean_jaccard'],4),flush=True)
    metrics={f:h.report(pred,list(g.values()),names) if all(x is not None for x in pred) else {'available':False,'evaluated_n':sum(x is not None for x in pred),'reason':'No feasible rule in at least one outer training fold; partial predictions are not a full nested estimate'} for f,pred in predictions_by_family.items()}
    print('Selecting final specification using development-only inner out-of-fold predictions...',flush=True)
    winners,scan=inner_select(indices,groupids,X,Y,p,p['seed']+1000,verbose=True)
    if winners['selected'] is None:
        b.dump(out/'three_label_infeasibility.json',dict(stage='final_development_selection',protocol_hash=b.digest(out/'protocol.json'),candidates=scan,note='No feasible three-label rule; model not frozen.'))
        raise ValueError('No feasible final three-label rule. See three_label_infeasibility.json.')
    summary=dict(protocol_hash=b.digest(out/'protocol.json'),development_n=len(ids),outer_folds=foldreports,
        nested_metrics=metrics,final_specification=winners['selected'],final_inner_candidates=scan,
        reference_positive_support={n:int(Y[:,j].sum()) for j,n in enumerate(names)},
        note='Nested metrics evaluate the selection procedure; final_inner candidates are selection fits, not independent tests. Rare-class performance is uncertain; zero-positive training folds use constant prevalence. Old test labels not read.')
    b.save(out/'nested_development_predictions.csv',audits);b.dump(out/'nested_cv_results.json',summary)
    if p.get('independent_third_relative',False):
        from q2_third_label_recalibration import export
        export(out,p,ids,g,predictions_by_family['selected'],
            {row['paper_id']:row['outer_fold'] for row in audits},scan,third_training_scans,winners['selected']['rule'])
    print('Nested CV summary:',{f:{k:m[k] for k in ['micro_F1','macro_F1','mean_jaccard','exact_match']} if m.get('available',True) else m for f,m in metrics.items()})
    print('Final development-only specification:',winners['selected'])


def freeze(a):
    out=Path(a.out);fresh(out/'frozen_score_mapping.json');p,s,rows,matrices=context(out);cv=b.load(out/'nested_cv_results.json')
    if cv['protocol_hash']!=b.digest(out/'protocol.json'):raise ValueError('Protocol changed after CV')
    g=label_file(out/'development_adjudication.csv',s['development_ids'],p['main_names']);pos={r['paper_id']:i for i,r in enumerate(rows)}
    spec=cv['final_specification']
    if p.get('require_three_label_rule',False) and spec['rule']['max_labels']!=3:raise ValueError('Three-label protocol requires a three-label rule; do not change frozen parameters manually')
    Y=np.array([[n in v for n in p['main_names']] for v in g.values()],dtype=int)
    X=matrices[spec['candidate']][[pos[i] for i in g]]
    model=fit_model(X,Y,spec['C'],p['seed']) if spec['family']=='learned' else None
    b.dump(out/'frozen_score_mapping.json',dict(version=VERSION,protocol_hash=b.digest(out/'protocol.json'),cv_hash=b.digest(out/'nested_cv_results.json'),specification=spec,model=model,
        label_source=p['label_source'],score_type='supervised_sigmoid_scores_not_raw_cosine' if model else 'raw_cosine',
        note='Frozen before new test sampling/evaluation. Reference identities and independence are not verified by code. Inner OOF constraints are not guaranteed on future data.'))
    print('Frozen:',spec)


def frozen(out):
    p,s,rows,X=context(out);f=b.load(out/'frozen_score_mapping.json')
    if f['protocol_hash']!=b.digest(out/'protocol.json') or f['cv_hash']!=b.digest(out/'nested_cv_results.json'):raise ValueError('Frozen protocol or CV changed')
    raw=X[f['specification']['candidate']];values=predict_model(f['model'],raw) if f['model'] else raw
    return p,s,rows,values,f


def prepare_test(a):
    out=Path(a.out);fresh(out/'fresh_test_split.json');fresh(out/'final_test_adjudication.csv');p,s,rows,values,f=frozen(out)
    excluded=set(s.get('excluded_prior_ids',[])+s['development_ids']+s['test_ids'])
    for path in a.exclude_split:
        split=b.load(Path(path));excluded.update(split.get('development_ids',[])+split['test_ids'])
    rng=random.Random(p['seed']+2000);pool=[]
    for group in h.groups(rows):
        if not any(r['paper_id'] in excluded for r in group):pool.append(rng.choice(sorted(group,key=lambda r:r['paper_id'])))
    sample=h.stratified(pool,a.test_n,rng,lambda r:r['Publication Year'])
    table=[{**{k:r.get(k,'') for k in ['paper_id','Article Title','Abstract','text','Publication Year']},'gold_disciplines':'','reviewer_id':'','evidence':''} for r in sample]
    b.save(out/'final_test_adjudication.csv',table)
    b.dump(out/'fresh_test_split.json',dict(test_ids=[r['paper_id'] for r in sample],excluded_ids=sorted(excluded),eligible_groups=len(pool),
        frozen_model_hash=b.digest(out/'frozen_score_mapping.json'),seed=p['seed']+2000,design='Proportional year-stratified internal held-out sample; one random representative per independent duplicate group. No predictions shown to annotators.',
        note='Prior IDs recorded in supplied splits are excluded. Other prior exposure must be supplied via --exclude-split. This is not external validation.'))
    print('Prepared',len(sample),'new blinded test records; eligible unused groups:',len(pool),'. Complete human labels before evaluate.')


def evaluate(a):
    out=Path(a.out);fresh(out/'fresh_test_evaluation.json');p,s,rows,values,f=frozen(out);split=b.load(out/'fresh_test_split.json')
    if split['frozen_model_hash']!=b.digest(out/'frozen_score_mapping.json'):raise ValueError('Model changed after test sampling')
    g=label_file(out/'final_test_adjudication.csv',split['test_ids'],p['main_names']);pos={r['paper_id']:i for i,r in enumerate(rows)}
    pred=predictions(values[[pos[i] for i in g]],p['main_names'],f['specification']['rule']);m=h.report(pred,list(g.values()),p['main_names'])
    m.update(test_n=len(g),labels_hash=b.digest(out/'final_test_adjudication.csv'),test_split_hash=b.digest(out/'fresh_test_split.json'),frozen_model_hash=b.digest(out/'frozen_score_mapping.json'),
        label_source='user_supplied_final_human_reference; annotator identity and independence not verified',
        note='Fresh internal held-out sample performance. Test once; do not use these outcomes to retune. Metrics are unweighted sample metrics, not full-corpus accuracy estimates.')
    b.dump(out/'fresh_test_evaluation.json',m);print('Fresh test:',{k:m[k] for k in ['micro_precision','micro_recall','micro_F1','macro_F1','mean_jaccard','exact_match']})


def apply(a):
    out=Path(a.out);fresh(out/'score_calibrated_assignments.csv');p,s,rows,values,f=frozen(out);m=b.load(out/'fresh_test_evaluation.json')
    for path,key in [('frozen_score_mapping.json','frozen_model_hash'),('fresh_test_split.json','test_split_hash'),('final_test_adjudication.csv','labels_hash')]:
        if b.digest(out/path)!=m[key]:raise ValueError('Final test or frozen model changed')
    rule=f['specification']['rule'];pred=predictions(values,p['main_names'],rule);years=collections.defaultdict(list)
    for r,labs,v in zip(rows,pred,values):
        r.update(disciplines=json.dumps(labs,ensure_ascii=False),breadth=len(labs),primary_discipline=labs[0],score_type=f['score_type'])
        for j,n in enumerate(p['main_names']):r['mapping_score_'+n]=float(v[j])
        years[r['Publication Year']].append(r)
    def counts(year,items):
        c=collections.Counter(x['breadth'] for x in items);n=len(items)
        return dict(year=year,N=n,single=c[1],double=c[2],triple=c[3],interdisciplinary=c[2]+c[3],interdisciplinary_share=(c[2]+c[3])/n)
    annual=[counts(y,z) for y,z in sorted(years.items())]
    for i,r in enumerate(annual):r['change_from_previous_observed_year_pp']=100*(r['interdisciplinary_share']-annual[i-1]['interdisciplinary_share']) if i else ''
    b.save(out/'score_calibrated_assignments.csv',rows);b.save(out/'score_calibrated_annual.csv',annual)
    sensitivity=[]
    for delta in [-.02,0,.02]:
        perturbed=rule.copy()
        for key in ['absolute','relative_second','relative_third']:perturbed[key]=min(1.,max(0.,rule[key]+delta))
        labels=predictions(values,p['main_names'],perturbed)
        sensitivity.append(dict(delta=delta,threshold_sensitivity_applicable=rule['max_labels']>1,interdisciplinary_share=sum(len(z)>1 for z in labels)/len(labels),changed_label_set_rate=sum(set(a)!=set(b) for a,b in zip(labels,pred))/len(pred)))
    b.save(out/'score_calibrated_sensitivity.csv',sensitivity)
    summary=counts('ALL',rows);summary.update(specification=f['specification'],score_type=f['score_type'],test_metrics=m,
        note='Full-corpus model estimates, not a human census. Test completion alone does not establish scientific adequacy. Single-label fallback cannot support claims that all papers are single-discipline.')
    b.dump(out/'score_calibrated_summary.json',summary);print('Full-corpus estimates:',counts('ALL',rows))


def report(a):
    raise ValueError('The archived dual-threshold report is not part of this release. Use run_project.py q2-report for the current independent-classifier workflow.')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['setup','cv','freeze','prepare-test','evaluate','apply','report','prepare-development-review'])
    parser.add_argument('--out',required=True);parser.add_argument('--three-label-out');parser.add_argument('--source');parser.add_argument('--scores-root');parser.add_argument('--seed',type=int,default=20261201)
    parser.add_argument('--enable-three-labels',action='store_true',help='setup only: prefer validated three-label rules; allow documented fallback if unsupported; never lower precision targets');parser.add_argument('--folds',type=int,default=3);parser.add_argument('--test-n',type=int,default=200);parser.add_argument('--exclude-split',action='append',default=[])
    parser.add_argument('--development-labels',help='setup: use this development label file instead of the source copy')
    parser.add_argument('--recalibrate-third-label',action='store_true',help='setup: require reviewed development labels; independently calibrate the third relative gate with unchanged precision/support constraints')
    a=parser.parse_args()
    if a.stage=='prepare-development-review':
        if not a.source:parser.error('prepare-development-review requires --source')
        from q2_third_label_recalibration import prepare
        prepare(a);return
    if a.development_labels and a.stage!='setup':parser.error('--development-labels is fixed at setup')
    if a.recalibrate_third_label and (a.stage!='setup' or not a.development_labels):parser.error('--recalibrate-third-label requires setup and --development-labels')
    if a.three_label_out and a.stage!='report':parser.error('--three-label-out is only used with report')
    if a.stage=='setup' and (not a.source or not a.scores_root or a.folds<2):parser.error('setup requires --source, --scores-root and --folds >=2')
    if a.enable_three_labels and a.stage!='setup':parser.error('--enable-three-labels is fixed during setup; use a new experiment directory')
    if a.stage=='prepare-test' and a.test_n<1:parser.error('--test-n must be positive')
    globals()[a.stage.replace('-','_')](a)
if __name__=='__main__':main()
