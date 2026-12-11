"""Development review and diagnostics for independent third-threshold calibration."""
import argparse,collections,json
from pathlib import Path
import q2_validated as b
import q2_human_validation as h

def validate_review(path,expected,names):
    rows=b.read(path);g=b.gold(path,expected,names)
    if any(not 1<=len(v)<=3 for v in g.values()):
        raise ValueError('Development labels must contain 1--3 main disciplines')
    allowed={'1','true','yes','confirmed'}
    pending=[r['paper_id'] for r in rows if r.get('expert_confirmed','').strip().lower() not in allowed]
    if pending:
        raise ValueError(f'{len(pending)} development records are not expert_confirmed. Complete the review before setup; test labels must not be substituted.')
    return g

def prepare(a):
    source=Path(a.source);out=Path(a.out)
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new empty review directory')
    split=b.load(source/'split.json');corpus=b.read(source/'corpus.csv')
    if b.digest(source/'corpus.csv')!=split['corpus_hash']:raise ValueError('Corpus hash mismatch')
    schema=b.load(Path(__file__).with_name('anchors_v2.json'))
    names=[n for n,v in schema['categories'].items() if v['kind']=='edition']
    original=b.gold(source/'development_adjudication.csv',split['development_ids'],names)
    byid={r['paper_id']:r for r in corpus}
    if len(byid)!=len(corpus):raise ValueError('Duplicate corpus IDs')
    if set(original)&set(split.get('test_ids',[])):raise ValueError('Development/test overlap')
    rows=[]
    for pid,labels in original.items():
        r=byid[pid]
        rows.append({**{k:r.get(k,'') for k in ['paper_id','Article Title','Abstract','text','Publication Year']},
          'previous_gold_disciplines':json.dumps(labels,ensure_ascii=False),
          'gold_disciplines':'','expert_confirmed':'','reviewer_id':'','evidence':''})
    out.mkdir(parents=True,exist_ok=True)
    b.save(out/'development_adjudication_review.csv',rows)
    b.dump(out/'development_review_manifest.json',dict(N=len(rows),
      source=str(source.resolve()),development_ids=list(original),
      source_labels_sha256=b.digest(source/'development_adjudication.csv'),
      source_split_sha256=b.digest(source/'split.json'),main_names=names,
      previous_breadth_counts=dict(collections.Counter(len(v) for v in original.values())),
      note='Development only; no test label files read. Blank gold labels require expert completion; previous labels are reference suggestions, not confirmed truth.'))
    instructions="""# Development reference review
Review titles and abstracts, consulting full text when necessary. Assign one to three formal categories for substantive research or explicit method applications, not incidental mentions.
Enter a JSON array in gold_disciplines. previous_gold_disciplines contains suggestions, not confirmed labels. Do not add categories to obtain a desired number of triple-label papers.
Set expert_confirmed=1 for completed records and provide reviewer_id and evidence. Confirmation is a user declaration, not verification of identity or review quality.
Use the completed file in a new experiment; do not change labels in a frozen experiment or use test performance to choose development labels.
"""
    (out/'development_review_notes.md').write_text(instructions,encoding='utf-8-sig')
    print(f'Prepared {len(rows)} development records: {out / "development_adjudication_review.csv"}')
    print('Complete gold_disciplines and set expert_confirmed=1 for every record before setup.')

def triple_metrics(pred,gold):
    n=len(gold);predicted=[i for i,p in enumerate(pred) if len(p)==3]
    actual=[i for i,g in enumerate(gold) if len(g)==3]
    tp=len(set(predicted)&set(actual))
    correct=sum(pred[i][2] in gold[i] for i in predicted)
    exact=sum(set(pred[i])==set(gold[i]) for i in predicted)
    return dict(N=n,reference_triple_count=len(actual),predicted_triple_count=len(predicted),
      third_correct=correct,third_precision=correct/len(predicted) if predicted else None,
      triple_detection_precision=tp/len(predicted) if predicted else None,
      triple_detection_recall=tp/len(actual) if actual else None,
      triple_set_exact_precision=exact/len(predicted) if predicted else None,
      note='Third-label correctness, triple-paper detection and exact triple-set correctness are distinct; undefined values are not zero or one.')

def export(out,p,ids,gold,pred,folds,final_scan,foldreports,selected_rule):
    gold_list=[gold[i] for i in ids]
    metrics=triple_metrics(pred,gold_list)
    report=dict(metrics,final_rule_max_labels=selected_rule['max_labels'])
    report['note']+=' Outer-held-out predictions only; no final/old test labels read.'
    b.dump(out/'third_label_outer_cv.json',report)
    audit=[]
    for pid,g,pr in zip(ids,gold_list,pred):
        third=pr[2] if len(pr)==3 else ''
        audit.append(dict(paper_id=pid,outer_fold=folds[pid],
          gold_disciplines=json.dumps(g,ensure_ascii=False),
          predicted_disciplines=json.dumps(pr,ensure_ascii=False),
          reference_triple=int(len(g)==3),predicted_triple=int(len(pr)==3),
          third_discipline=third,third_correct=int(third in g) if third else '',
          exact_label_set=int(set(g)==set(pr)),
          review_reason='missed_reference_triple' if len(g)==3 and len(pr)<3 else
                        'incorrect_third_label' if third and third not in g else
                        'incorrect_triple_label_set' if third and set(g)!=set(pr) else ''))
    b.save(out/'development_third_label_oof_audit.csv',audit)
    candidates=[]
    for stage,scan in [('final_development',final_scan)]+[(f'outer_training_fold_{i+1}',r) for i,r in enumerate(foldreports)]:
        for spec in scan:
            rule=spec.get('rule');diag=(rule or {}).get('three_label_diagnostics',{})
            candidates.append(dict(stage=stage,candidate=spec['candidate'],family=spec['family'],
              C=spec.get('C',''),max_labels=(rule or {}).get('max_labels',''),
              mean_jaccard=(rule or {}).get('mean_jaccard',''),
              **diag))
    # CSV fields are fixed across null/raw/learned candidates.
    keys=list(dict.fromkeys(k for r in candidates for k in r))
    b.save(out/'third_label_candidate_diagnostics.csv',[{k:r.get(k,'') for k in keys} for r in candidates])
    print('Third-label nested OOF:',metrics,flush=True)

