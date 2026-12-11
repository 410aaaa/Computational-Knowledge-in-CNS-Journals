"""Human-reference Q2: prepare -> independent annotation -> calibrate -> evaluate -> apply."""
import argparse,collections,json,random,shutil
from pathlib import Path
import q2_validated as b
import q2_encoding_compare as q


def fresh(path):
    if path.exists():raise ValueError(f'Output already frozen: {path}')


def groups(rows):
    parent=list(range(len(rows)));seen={}
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(rows):
        for key in b.keys(r):
            if key in seen:parent[find(i)]=find(seen[key])
            seen[key]=i
    out=collections.defaultdict(list)
    for i,r in enumerate(rows):out[find(i)].append(r)
    return list(out.values())


def stratified(rows,n,rng,key):
    if n<1 or n>len(rows):raise ValueError('Insufficient fresh records for requested sample')
    strata=collections.defaultdict(list)
    for r in rows:strata[key(r)].append(r)
    quotas={s:int(n*len(v)/len(rows)) for s,v in strata.items()}
    order=sorted(strata,key=lambda s:(-(n*len(strata[s])/len(rows)-quotas[s]),s))
    for s in order[:n-sum(quotas.values())]:quotas[s]+=1
    sample=[]
    for s in sorted(strata):sample+=rng.sample(sorted(strata[s],key=lambda r:r['paper_id']),quotas[s])
    return sample


def prepare(a):
    out=Path(a.out);src=Path(a.source)
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new empty output directory')
    _,schema,prior=b.context(argparse.Namespace(out=str(src)));scores=b.checked_scores(src)
    rows=b.read(src/'corpus.csv');names=[n for n,v in schema['categories'].items() if v['kind']=='edition']
    excluded=set(prior['development_ids']+prior['test_ids'])
    for path in a.exclude_split:
        s=b.load(Path(path));excluded.update(s['development_ids']+s['test_ids'])
    rng=random.Random(a.seed);pool=[]
    for group in groups(rows):
        if not any(r['paper_id'] in excluded for r in group):pool.append(rng.choice(sorted(group,key=lambda r:r['paper_id'])))
    def key(r):
        primary=max(names,key=lambda n:float(scores[r['paper_id']]['similarity_'+n]))
        return r['Publication Year']+' | '+primary
    if a.dev+a.test>len(pool):raise ValueError(f'Fresh duplicate-group representatives: {len(pool)}; requested {a.dev+a.test}')
    test=stratified(pool,a.test,rng,key);taken={r['paper_id'] for r in test}
    dev=stratified([r for r in pool if r['paper_id'] not in taken],a.dev,rng,key)
    out.mkdir(parents=True,exist_ok=True)
    for name in ['corpus.csv','scores.csv','score_manifest.json']:shutil.copy2(src/name,out/name)
    split={'corpus_hash':b.digest(out/'corpus.csv'),'development_ids':[r['paper_id'] for r in dev],
           'test_ids':[r['paper_id'] for r in test],'seed':a.seed,'N':len(rows),
           'eligible_duplicate_groups':len(pool),'excluded_prior_ids':sorted(excluded),
           'design':'Proportional stratified sampling by year x fixed model top-1; one random representative per duplicate group. Internal held-out human-reference test, not external validation.'}
    b.dump(out/'split.json',split)
    audit=[]
    for part,sample in [('development',dev),('test',test)]:
        blind=[{**{k:r.get(k,'') for k in ['paper_id','Article Title','Abstract','Publication Year']},
                'disciplines':'','expert_id':'','evidence':''} for r in sample]
        for expert in ['expert1','expert2']:b.save(out/f'{part}_{expert}.csv',blind)
        b.save(out/f'{part}_adjudication.csv',[{**{k:r.get(k,'') for k in ['paper_id','Article Title','Abstract','text']},'gold_disciplines':'','adjudicator_id':'','evidence':''} for r in sample])
        audit += [{'partition':part,'paper_id':r['paper_id'],'sampling_stratum':key(r)} for r in sample]
    b.save(out/'sampling_audit_do_not_send_to_experts.csv',audit)
    b.dump(out/'human_protocol.json',{'main_names':names,'label_source':'user_reported_human_confirmed_final_adjudication',
        'absolute_grid':[i/100 for i in range(50,101)],'relative_grid':[i/100 for i in range(90,101)],
        'secondary_precision_target':a.p2,'third_precision_target':a.p3,'minimum_support':a.min_support,
        'initial_rule':dict(absolute=.8,relative_second=.95,relative_third=.95,max_labels=3),
        'scores_hash':b.digest(out/'scores.csv'),'split_hash':b.digest(out/'split.json'),
        'source':str(src.resolve()),'metrics_scope':'Unweighted held-out sample metrics; not population-weighted estimates.'})
    print(f'Prepared {len(dev)} development + {len(test)} test records; fresh eligible groups={len(pool)}. Complete independent human annotation before calibration.')


def context(out):
    b.context(argparse.Namespace(out=str(out)));p=b.load(out/'human_protocol.json');s=b.load(out/'split.json');scores=b.checked_scores(out)
    if p['scores_hash']!=b.digest(out/'scores.csv') or p['split_hash']!=b.digest(out/'split.json'):raise ValueError('Frozen sample or scores changed')
    return p,s,scores


def human_labels(out,part,expected,names):
    # Read final user-confirmed labels only; AI suggestion columns are never used.
    if part not in ['development','test']:raise ValueError('Invalid label partition')
    path=out/f'{part}_adjudication.csv'
    gold=b.gold(path,expected,names)
    if any(not 1<=len(v)<=3 for v in gold.values()):
        raise ValueError('Final gold_disciplines must contain 1--3 main disciplines per paper')
    return gold,{'source':'user_reported_human_confirmed_final_adjudication',
        'file_hashes':{path.name:b.digest(path)},'label_column':'gold_disciplines',
        'note':'Final labels were reported as human-completed by the user. AI preannotation was previously provided. No independent dual-expert process or inter-expert agreement is inferred; expert identity, evidence and independence are not verified by code.'}


def report(pred,gold,names):
    m=q.evaluate_labels(pred,gold,names)
    tp=sum(len(set(p)&set(g)) for p,g in zip(pred,gold));den=sum(len(p)+len(g) for p,g in zip(pred,gold))
    m['micro_F1']=2*tp/den
    m['sample_F1']=sum(2*len(set(p)&set(g))/(len(p)+len(g)) for p,g in zip(pred,gold))/len(gold)
    m['metrics_scope']='Unweighted stratified held-out sample; not a population-weighted accuracy estimate.'
    return m


def calibrate(a):
    out=Path(a.out);target=out/'frozen_human_mapping.json';fresh(target);p,s,scores=context(out)
    g,provenance=human_labels(out,'development',s['development_ids'],p['main_names'])
    best,scan=q.search(scores,g,p['main_names'],p)
    baseline=report([q.select(scores[i],p['main_names'],p['initial_rule']) for i in g],list(g.values()),p['main_names'])
    calibrated=report([q.select(scores[i],p['main_names'],best) for i in g],list(g.values()),p['main_names'])
    b.save(out/'human_development_threshold_scan.csv',scan)
    b.dump(target,{'parameters':best,'main_names':p['main_names'],'protocol_hash':b.digest(out/'human_protocol.json'),
        'development_provenance':provenance,'initial_development_metrics':baseline,'calibrated_development_metrics':calibrated,
        'note':'Selected on development labels only. Development fit is not independent test performance. No automatic reduction of precision constraints.'})
    print('Frozen development-only parameters:',best)


def frozen(out):
    p,s,scores=context(out);f=b.load(out/'frozen_human_mapping.json')
    if f['protocol_hash']!=b.digest(out/'human_protocol.json'):raise ValueError('Protocol changed after calibration')
    for name,h in f['development_provenance']['file_hashes'].items():
        if h!=b.digest(out/name):raise ValueError('Development annotations changed after calibration')
    return p,s,scores,f


def evaluate(a):
    out=Path(a.out);target=out/'human_test_evaluation.json';fresh(target);p,s,scores,f=frozen(out)
    g,provenance=human_labels(out,'test',s['test_ids'],p['main_names'])
    m=report([q.select(scores[i],p['main_names'],f['parameters']) for i in g],list(g.values()),p['main_names'])
    m.update(test_n=len(g),human_provenance=provenance,frozen_mapping_hash=b.digest(out/'frozen_human_mapping.json'),
             note='Internal held-out human-reference performance. Test evaluated once; do not tune using these results. Final human-confirmed labels are read directly from adjudication files. Prior AI assistance is disclosed; no independent dual-expert process is inferred.')
    b.dump(target,m);print('Human test:',{k:m[k] for k in ['micro_precision','micro_recall','micro_F1','macro_F1','mean_jaccard','exact_match']})


def apply(a):
    out=Path(a.out);fresh(out/'human_discipline_assignments.csv');p,s,scores,f=frozen(out)
    validation=b.load(out/'human_test_evaluation.json')
    if validation['frozen_mapping_hash']!=b.digest(out/'frozen_human_mapping.json'):raise ValueError('Test evaluation does not match frozen model')
    for name,h in validation['human_provenance']['file_hashes'].items():
        if h!=b.digest(out/name):raise ValueError('Test annotations changed after evaluation')
    rows=b.read(out/'corpus.csv');rule=f['parameters']
    for r in rows:
        labs=q.select(scores[r['paper_id']],p['main_names'],rule)
        r.update(disciplines=json.dumps(labs,ensure_ascii=False),breadth=len(labs),primary_discipline=labs[0])
    years=collections.defaultdict(list)
    for r in rows:years[r['Publication Year']].append(r)
    def counts(year,records):
        n=len(records);c=collections.Counter(r['breadth'] for r in records)
        return dict(year=year,N=n,single=c[1],double=c[2],triple=c[3],interdisciplinary=c[2]+c[3],interdisciplinary_share=(c[2]+c[3])/n)
    b.save(out/'human_discipline_assignments.csv',rows)
    b.save(out/'human_annual_interdisciplinarity.csv',[counts(y,v) for y,v in sorted(years.items())])
    sensitivity=[]
    for delta in [-.02,0,.02]:
        r=rule.copy()
        for key in ['absolute','relative_second','relative_third']:r[key]=min(1.,max(0.,r[key]+delta))
        pred=[q.select(scores[x['paper_id']],p['main_names'],r) for x in rows]
        sensitivity.append(dict(delta=delta,**r,threshold_sensitivity_applicable=rule['max_labels']>1,
            interdisciplinary_share=sum(len(x)>1 for x in pred)/len(pred),
            changed_label_set_rate=sum(set(x)!=set(json.loads(row['disciplines'])) for x,row in zip(pred,rows))/len(rows)))
    b.save(out/'human_threshold_sensitivity.csv',sensitivity)
    summary=counts('ALL',rows);summary.update(label_source=f['development_provenance']['source'],test_metrics=validation,
        multi_label_rule_supported=rule['max_labels']>1,note='Full-corpus model estimates, not human-census truth. Sensitivity is descriptive, not a confidence interval. Inspect held-out performance before manuscript use.')
    b.dump(out/'human_mapping_summary.json',summary);print('Full corpus:',{k:v for k,v in summary.items() if k not in ['test_metrics']})


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['prepare','calibrate','evaluate','apply'])
    parser.add_argument('--out',required=True);parser.add_argument('--source');parser.add_argument('--dev',type=int,default=300);parser.add_argument('--test',type=int,default=200)
    parser.add_argument('--seed',type=int,default=20261201);parser.add_argument('--exclude-split',action='append',default=[])
    parser.add_argument('--p2',type=float,default=.8);parser.add_argument('--p3',type=float,default=.8);parser.add_argument('--min-support',type=int,default=10)
    a=parser.parse_args()
    if a.stage=='prepare' and (not a.source or a.dev<1 or a.test<1 or not 0<a.p2<=1 or not 0<a.p3<=1 or a.min_support<1):parser.error('prepare requires --source, positive sample sizes/support and precision targets in (0,1]')
    globals()[a.stage](a)
if __name__=='__main__':main()
