"""Q2: calibrated absolute/relative thresholds, 1--3 primary editions."""
import argparse,json,math,shutil
from pathlib import Path
import q2_validated as base

RULE='dual_threshold_top1_reference_v1'
ABS_GRID=[i/100 for i in range(50,101)]
REL_GRID=[i/100 for i in range(80,101)]

def select(scores,names,absolute,relative):
    if not names or not 0<=absolute<=1 or not 0<=relative<=1:
        raise ValueError('Invalid names or thresholds')
    ranked=sorted(names,key=lambda n:-float(scores['similarity_'+n]))
    vals=[float(scores['similarity_'+n]) for n in ranked]
    if any(not math.isfinite(v) or not -1.00001<=v<=1.00001 for v in vals):
        raise ValueError('Invalid similarity')
    # Primary always retained; secondary and tertiary both compare with top-1.
    result=[ranked[0]]
    if vals[0]>0:
        result += [n for n,v in zip(ranked[1:3],vals[1:3])
                   if v>=absolute and v>=relative*vals[0]]
    return result

def low_primary(scores,names,absolute):
    return max(float(scores['similarity_'+n]) for n in names)<absolute or max(float(scores['similarity_'+n]) for n in names)<=0

def labels(path,expected,names):
    g=base.gold(path,expected,names)
    if any(not 1<=len(v)<=3 for v in g.values()):
        raise ValueError('Reference labels must contain 1--3 disciplines; do not silently truncate')
    return g

def metrics(pred,actual,names):
    m=base.metrics(pred,actual,names)
    matrix=[[0]*3 for _ in range(3)]
    for p,g in zip(pred,actual):matrix[len(g)-1][len(p)-1]+=1
    m['cardinality_confusion']={'rows_gold':[1,2,3],'columns_predicted':[1,2,3],'matrix':matrix}
    m['cardinality_accuracy']=sum(matrix[i][i] for i in range(3))/len(actual)
    m['at_least_two']=base.binary([len(p)>=2 for p in pred],[len(g)>=2 for g in actual])
    m['three_labels']=base.binary([len(p)==3 for p in pred],[len(g)==3 for g in actual])
    m['secondary_label_precision']=sum(n in g for p,g in zip(pred,actual) for n in p[1:])/sum(len(p)-1 for p in pred) if any(len(p)>1 for p in pred) else None
    m['third_label_precision']=sum(p[2] in g for p,g in zip(pred,actual) if len(p)==3)/sum(len(p)==3 for p in pred) if any(len(p)==3 for p in pred) else None
    return m

def reuse(a):
    source=Path(a.source);out=Path(a.out)
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new empty output directory')
    base.context(argparse.Namespace(out=str(source)));base.checked_scores(source)
    required=['corpus.csv','split.json','scores.csv','score_manifest.json']
    out.mkdir(parents=True,exist_ok=True)
    for name in required:shutil.copy2(source/name,out/name)
    base.dump(out/'reuse_manifest.json',{'source':str(source.resolve()),'note':'Same corpus, scores and split; not a new independent test. No labels or old assignments copied.'})
    print('Frozen scores reused; embeddings need not be recomputed. Test split is unchanged.')

def calibrate(a):
    out,schema,split=base.context(a)
    if (out/'frozen_mapping.json').exists():raise ValueError('Thresholds already frozen; use a new output directory')
    names=[n for n,v in schema['categories'].items() if v['kind']=='edition']
    scores=base.checked_scores(out);g=labels(a.labels,split['development_ids'],names);actual=list(g.values());rows=[]
    for absolute in ABS_GRID:
        for relative in REL_GRID:
            pred=[select(scores[i],names,absolute,relative) for i in g]
            m=base.metrics(pred,actual,names)
            rows.append({'absolute_threshold':absolute,'relative_threshold':relative,
                'macro_F1':m['macro_F1'],'micro_precision':m['micro_precision'],
                'micro_recall':m['micro_recall'],'exact_match':m['exact_match'],
                'mean_jaccard':m['mean_jaccard'],'single_rate':sum(len(p)==1 for p in pred)/len(pred),
                'double_rate':sum(len(p)==2 for p in pred)/len(pred),'triple_rate':sum(len(p)==3 for p in pred)/len(pred)})
    # Fixed objective and tie break; no test labels used.
    best=max(rows,key=lambda r:(r['macro_F1'],r['absolute_threshold'],r['relative_threshold']))
    base.save(out/'development_dual_threshold_scan.csv',rows)
    base.dump(out/'frozen_mapping.json',{'rule_version':RULE,'main_names':names,
        'absolute_threshold':best['absolute_threshold'],'relative_threshold':best['relative_threshold'],
        'objective':'development macro-F1; ties choose higher absolute then higher relative threshold',
        'absolute_grid':ABS_GRID,'relative_grid':REL_GRID,'development_result':best,
        'scores_hash':base.digest(out/'scores.csv'),'development_labels_hash':base.digest(Path(a.labels)),
        'reference_labels_provenance':a.label_source,
        'grid_boundary_optimum':best['absolute_threshold'] in [ABS_GRID[0],ABS_GRID[-1]] or best['relative_threshold'] in [REL_GRID[0],REL_GRID[-1]],
        'note':'Primary forced; at most three editions; secondary/tertiary compare directly to primary. Cosine is not a calibrated probability. No independent performance claim.'})
    print('Development calibration:',best)

def frozen(out):
    f=base.load(out/'frozen_mapping.json')
    if f.get('rule_version')!=RULE:raise ValueError('Incompatible single-threshold/legacy results; calibrate in a new directory')
    if f['scores_hash']!=base.digest(out/'scores.csv'):raise ValueError('Frozen scores changed')
    return f

def apply(a):
    out,schema,split=base.context(a);scores=base.checked_scores(out);f=frozen(out)
    if (out/'discipline_assignments.csv').exists():raise ValueError('Assignments already exist')
    names=f['main_names'];at=f['absolute_threshold'];rt=f['relative_threshold'];rows=base.read(out/'corpus.csv')
    for r in rows:
        score=scores[r['paper_id']];p=select(score,names,at,rt)
        r.update(disciplines=json.dumps(p,ensure_ascii=False),breadth=len(p),primary_discipline=p[0],
            primary_below_absolute_threshold=low_primary(score,names,at),mapping_status='single' if len(p)==1 else 'multiple')
        for n,v in schema['categories'].items():
            if v['kind']=='collection':r['supplementary_similarity_'+n]=score['similarity_'+n]
    base.save(out/'discipline_assignments.csv',rows)
    scan=[]
    # A 5 x 5 local perturbation grid; both parameters vary independently.
    for absolute in sorted({round(min(1.,max(0.,at+d)),6) for d in [-.04,-.02,0,.02,.04]}):
        for relative in sorted({round(min(1.,max(0.,rt+d)),6) for d in [-.04,-.02,0,.02,.04]}):
            ps=[select(scores[r['paper_id']],names,absolute,relative) for r in rows]
            scan.append({'absolute_threshold':absolute,'relative_threshold':relative,
                'single_rate':sum(len(p)==1 for p in ps)/len(ps),'double_rate':sum(len(p)==2 for p in ps)/len(ps),
                'triple_rate':sum(len(p)==3 for p in ps)/len(ps),'multiple_rate':sum(len(p)>1 for p in ps)/len(ps),
                'low_primary_rate':sum(low_primary(scores[r['paper_id']],names,absolute) for r in rows)/len(rows),
                'changed_label_set_rate':sum(set(p)!=set(json.loads(r['disciplines'])) for p,r in zip(ps,rows))/len(rows),
                'note':'Full-corpus sensitivity only; not test performance or a confidence interval'})
    base.save(out/'mapping_sensitivity_dual.csv',scan)
    summary={'N':len(rows),'breadth_counts':{str(k):sum(r['breadth']==k for r in rows) for k in [1,2,3]},
             'low_primary_count':sum(r['primary_below_absolute_threshold'] for r in rows),'rule_version':RULE}
    base.dump(out/'mapping_summary_dual.json',summary);print('Assignments:',summary)

def evaluate(a):
    out,schema,split=base.context(a);scores=base.checked_scores(out);f=frozen(out)
    path=out/'mapping_validation_dual.json'
    if path.exists():raise ValueError('Test evaluation already frozen; do not reuse for tuning')
    g=labels(a.labels,split['test_ids'],f['main_names'])
    ps=[select(scores[i],f['main_names'],f['absolute_threshold'],f['relative_threshold']) for i in g]
    actual=list(g.values());m=metrics(ps,actual,f['main_names']);n=len(actual);k=sum(len(x)>1 for x in actual)
    m.update(test_n=n,reference_multiple_record_share=k/n,reference_multiple_wilson95=base.wilson_interval(k,n),
        labels_provenance=a.label_source,labels_hash=base.digest(Path(a.labels)),frozen_mapping_hash=base.digest(out/'frozen_mapping.json'),
        note='Reference-label comparison; AI/unspecified labels are not independent human validation. Record-level SRS interval, without finite-population correction. Previously viewed tests are not fresh independent evidence.')
    base.dump(path,m);print('Reference evaluation: macro-F1',m['macro_F1'],'exact match',m['exact_match'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','score','reuse','calibrate','apply','evaluate']);p.add_argument('--out',required=True)
    p.add_argument('--source');p.add_argument('--input');p.add_argument('--labels');p.add_argument('--label-source',choices=['ai_assisted','human_confirmed','unspecified'],default='unspecified')
    p.add_argument('--config',default=str(Path(__file__).with_name('config.json')));p.add_argument('--dev',type=int,default=300);p.add_argument('--test',type=int,default=200);p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.stage=='reuse' and not a.source:p.error('--source required')
    if a.stage=='prepare' and not a.input:p.error('--input required')
    if a.stage in ['calibrate','evaluate'] and not a.labels:p.error('--labels required')
    if a.stage in ['prepare','score']:getattr(base,a.stage)(a)
    else:globals()[a.stage](a)
if __name__=='__main__':main()
