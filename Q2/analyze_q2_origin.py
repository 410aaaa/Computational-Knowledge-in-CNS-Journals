"""Export complete Q2 descriptive tables for Origin. Standard library only; never edits classifications."""
import argparse,csv,json,collections,itertools,math,hashlib
from pathlib import Path
YEARS=list(range(2016,2026))
CODES=['ABES','AH','CM','ECT','LS','PCES','SBS']
ZH=['Agriculture, Biology & Environmental Sciences','Arts & Humanities','Clinical Medicine','Engineering, Computing & Technology','Life Sciences','Physical, Chemical & Earth Sciences','Social & Behavioral Sciences']
def read(p):
 csv.field_size_limit(20000000)
 for enc in ['utf-8-sig','gb18030']:
  try:
   with p.open(encoding=enc,newline='') as f:return list(csv.DictReader(f))
  except UnicodeDecodeError:pass
 raise ValueError('Unknown CSV encoding')
def save(p,rows,fields=None):
 fields=fields or list(rows[0])
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pct(n,d):return round(100*n/d,8) if d else None
def change(now,old):return pct(now-old,old) if old else None
def grow(series):
 first,last=series[0],series[-1]
 return dict(start_year=2016,end_year=2025,annual_intervals=9,start_count=first,end_count=last,
  change_count=last-first,growth_2016_2025_pct=change(last,first),
  CAGR_pct=round(100*((last/first)**(1/9)-1),8) if first else None,
  growth_status='defined' if first else 'new_from_zero' if last else 'zero_baseline_no_endpoint_growth',
  total_10_years=sum(series),first_positive_year=next((y for y,v in zip(YEARS,series) if v>0),None))
def analyze(a):
 inp=Path(a.input);out=Path(a.out)
 if out.exists() and any(out.iterdir()):raise ValueError('Use a new empty output directory; no overwrite')
 schema=json.loads(Path(a.anchors).read_text(encoding='utf-8-sig'))
 names=[n for n,v in schema['categories'].items() if v['kind']=='edition']
 assert len(names)==7
 name_to_code=dict(zip(names,CODES));code_to_name=dict(zip(CODES,names))
 rows=read(inp);ids=[r['paper_id'] for r in rows]
 if len(set(ids))!=len(ids):raise ValueError('Duplicate paper_id')
 papers=[];annual=collections.Counter();field=collections.Counter();frac=collections.Counter();comb=collections.Counter();pair=collections.Counter()
 for r in rows:
  year=int(r['Publication Year']);labels=json.loads(r['disciplines'])
  if year not in YEARS or not 1<=len(labels)<=3 or len(set(labels))!=len(labels) or not set(labels)<=set(names):raise ValueError('Invalid year/labels')
  if int(r['breadth'])!=len(labels):raise ValueError('Breadth mismatch')
  codes=tuple(c for c in CODES if code_to_name[c] in labels);k=len(codes);key='+'.join(codes)
  annual[year,'ALL']+=1;annual[year,{1:'SINGLE',2:'DOUBLE',3:'TRIPLE'}[k]]+=1
  if k>1:annual[year,'MULTI']+=1
  comb[year,key]+=1
  for c in codes:
   field[year,c,'TOTAL']+=1;field[year,c,'ONLY' if k==1 else 'INCLUDE']+=1
   field[year,c,'DOUBLE' if k==2 else 'TRIPLE' if k==3 else 'SINGLE']+=1
   frac[year,c]+=1/k
  for x,z in itertools.combinations(codes,2):pair[year,x,z]+=1
  papers.append(dict(paper_id=r['paper_id'],year=year,title=r.get('Article Title',''),
   disciplines=json.dumps(labels,ensure_ascii=False),combination=key,breadth=k,
   class_type={1:'SINGLE',2:'DOUBLE',3:'TRIPLE'}[k],mapping_status=r.get('mapping_status',''),
   needs_review=int(r.get('needs_review','0')),primary_discipline=r.get('primary_discipline','')))
 n=len(papers);groups=['ALL','SINGLE','DOUBLE','TRIPLE','MULTI'];modes=['TOTAL','ONLY','INCLUDE','DOUBLE','TRIPLE']
 combos=[tuple(x) for k in [1,2,3] for x in itertools.combinations(CODES,k)]
 pairs=list(itertools.combinations(CODES,2));out.mkdir(parents=True,exist_ok=True);catalog=[]
 def emit(name,data,meaning):
  assert data
  save(out/name,data);catalog.append(dict(file=name,rows=len(data),columns=len(data[0]),description=meaning))
 emit('00_discipline_dictionary.csv',[dict(code=c,discipline=en,discipline_label=zh) for c,en,zh in zip(CODES,names,ZH)],'Seven formal category codes; ECT denotes the entire engineering, computing and technology category')
 emit('01_publication_classification.csv',papers,'Publication-level model classifications with unique record IDs')
 annual_rows=[]
 for y in YEARS:
  z={'year':y}
  for g in groups:
   v=annual[y,g];z[g+'_count']=v;z[g+'_share_pct']=pct(v,annual[y,'ALL'])
   z[g+'_yoy_count_pct']=change(v,annual[y-1,g]) if y>2016 else None
   z[g+'_change_count']=v-annual[y-1,g] if y>2016 else None
   z[g+'_growth_since_2016_pct']=change(v,annual[2016,g])
   prev=pct(annual[y-1,g],annual[y-1,'ALL'])
   z[g+'_share_change_pp']=z[g+'_share_pct']-prev if y>2016 and prev is not None else None
  annual_rows.append(z)
 emit('02_annual_breadth_counts_shares_growth.csv',annual_rows,'Annual counts, shares, year-on-year changes and growth since 2016; SINGLE has one label and MULTI has two or three')
 growth_rows=[dict(series_type='breadth',series=g,**grow([annual[y,g] for y in YEARS])) for g in groups]
 emit('03_breadth_10year_growth.csv',growth_rows,'Endpoint growth from 2016 to 2025 and CAGR over nine intervals')
 field_long=[]
 for c in CODES:
  for y in YEARS:
   z=dict(year=y,code=c,discipline=code_to_name[c],corpus_N=annual[y,'ALL'])
   for mode in modes:
    v=field[y,c,mode];z[mode+'_count']=v;z[mode+'_corpus_share_pct']=pct(v,annual[y,'ALL'])
    z[mode+'_yoy_pct']=change(v,field[y-1,c,mode]) if y>2016 else None
    z[mode+'_share_change_pp']=(pct(v,annual[y,'ALL'])-pct(field[y-1,c,mode],annual[y-1,'ALL'])) if y>2016 else None
   z['INCLUDE_within_field_pct']=pct(field[y,c,'INCLUDE'],field[y,c,'TOTAL'])
   z['ONLY_within_field_pct']=pct(field[y,c,'ONLY'],field[y,c,'TOTAL'])
   z['fractional_count']=round(frac[y,c],10)
   field_long.append(z)
 emit('04_discipline_annual_long.csv',field_long,'Seven categories across ten years; INCLUDE denotes cross-category publications; TOTAL=ONLY+INCLUDE')
 field_growth=[];field_summary=[]
 for c in CODES:
  totals={mode:sum(field[y,c,mode] for y in YEARS) for mode in modes}
  z=dict(code=c,discipline=code_to_name[c],**{m+'_count':v for m,v in totals.items()},
    TOTAL_corpus_share_pct=pct(totals['TOTAL'],n),ONLY_corpus_share_pct=pct(totals['ONLY'],n),
    INCLUDE_corpus_share_pct=pct(totals['INCLUDE'],n),
    INCLUDE_within_field_pct=pct(totals['INCLUDE'],totals['TOTAL']),
    fractional_count=round(sum(frac[y,c] for y in YEARS),10))
  for mode in modes:
   gr=grow([field[y,c,mode] for y in YEARS])
   field_growth.append(dict(series_type='discipline',series=c+'_'+mode,code=c,discipline=code_to_name[c],mode=mode,**gr))
   for key in ['start_count','end_count','change_count','growth_2016_2025_pct','CAGR_pct','growth_status']:z[mode+'_'+key]=gr[key]
  field_summary.append(z)
 emit('05_discipline_summary_ONLY_INCLUDE.csv',field_summary,'Disciplinary totals, ONLY, INCLUDE, double/triple participation and ten-year growth')
 emit('06_discipline_10year_growth_long.csv',field_growth,'Growth of disciplinary TOTAL/ONLY/INCLUDE/DOUBLE/TRIPLE series')
 for filename,kind in [('07_discipline_annual_counts_wide.csv','count'),('08_discipline_annual_yoy_wide.csv','yoy'),('09_discipline_annual_corpus_share_wide.csv','share')]:
  data=[]
  for y in YEARS:
   z={'year':y}
   for c in CODES:
    for mode in modes:
     v=field[y,c,mode]
     z[c+'_'+mode]=v if kind=='count' else change(v,field[y-1,c,mode]) if kind=='yoy' and y>2016 else None if kind=='yoy' else pct(v,annual[y,'ALL'])
   data.append(z)
  emit(filename,data,'Origin wide table: year is the first column; remaining columns are discipline-by-counting-mode series. '+kind)
 all_combos=[];combo_annual=[]
 for cs in combos:
  key='+'.join(cs);series=[comb[y,key] for y in YEARS];total=sum(series);k=len(cs)
  gr=grow(series)
  all_combos.append(dict(combination=key,breadth=k,disciplines=json.dumps([code_to_name[c] for c in cs],ensure_ascii=False),
    N=total,share_of_all_pct=pct(total,n),share_within_breadth_pct=pct(total,sum(annual[y,{1:'SINGLE',2:'DOUBLE',3:'TRIPLE'}[k]] for y in YEARS)),**gr))
  for y,v in zip(YEARS,series):
   combo_annual.append(dict(year=y,combination=key,breadth=k,N=v,corpus_share_pct=pct(v,annual[y,'ALL']),
    yoy_pct=change(v,comb[y-1,key]) if y>2016 else None))
 emit('10_exact_combinations_summary.csv',all_combos,'All exact combinations of one to three categories; each publication belongs to one combination; zero counts retained')
 emit('11_exact_combinations_annual_long.csv',combo_annual,'Annual exact-combination counts, shares and year-on-year growth')
 observed=[x['combination'] for x in all_combos if x['N']>0]
 emit('12_exact_combinations_annual_wide.csv',[dict(year=y,**{key:comb[y,key] for key in observed}) for y in YEARS],'Origin wide table of exact combinations observed during the study period')
 pair_summary=[];pair_annual=[]
 for x,z in pairs:
  series=[pair[y,x,z] for y in YEARS];total=sum(series)
  pair_summary.append(dict(pair=x+'+'+z,code_1=x,code_2=z,N=total,
    exact_double_N=sum(comb[y,x+'+'+z] for y in YEARS),
    in_triple_N=total-sum(comb[y,x+'+'+z] for y in YEARS),**grow(series)))
  for y,v in zip(YEARS,series):pair_annual.append(dict(year=y,pair=x+'+'+z,N=v,yoy_pct=change(v,pair[y-1,x,z]) if y>2016 else None))
 emit('13_pair_cooccurrence_summary.csv',pair_summary,'Pair co-occurrence includes two- and three-label publications; distinguish it from exact two-label combinations')
 emit('14_pair_cooccurrence_annual.csv',pair_annual,'Annual pair co-occurrence counts and year-on-year growth')
 matrix=[];exactmatrix=[]
 for c in CODES:
  z={'code':c};d={'code':c}
  for v in CODES:
   cs=tuple(x for x in CODES if x in (c,v))
   z[v]=sum(field[y,c,'TOTAL'] for y in YEARS) if c==v else sum(pair[(y,)+cs] for y in YEARS)
   d[v]=0 if c==v else sum(comb[y,'+'.join(cs)] for y in YEARS)
  matrix.append(z);exactmatrix.append(d)
 emit('15_pair_cooccurrence_matrix.csv',matrix,'Symmetric co-occurrence matrix; diagonal is category TOTAL; a triple-label publication contributes three off-diagonal pairs')
 emit('16_exact_double_matrix.csv',exactmatrix,'Exactly two-label publications only; diagonal is zero')
 emit('17_exact_triple_combinations.csv',[x for x in all_combos if x['breadth']==3],'All 35 possible exact three-category combinations, including zero counts')
 composition=[]
 for c in CODES:
  include=sum(field[y,c,'INCLUDE'] for y in YEARS);total=sum(field[y,c,'TOTAL'] for y in YEARS)
  for cs in combos:
   if len(cs)<2 or c not in cs:continue
   key='+'.join(cs);v=sum(comb[y,key] for y in YEARS)
   if v:composition.append(dict(code=c,discipline=code_to_name[c],combination=key,breadth=len(cs),N=v,
    share_of_field_INCLUDE_pct=pct(v,include),share_of_field_TOTAL_pct=pct(v,total)))
 emit('18_field_INCLUDE_combination_composition.csv',composition,'Composition of each disciplinary INCLUDE subset by exact combination; within-field shares sum to 100%')
 emit('19_fractional_discipline_annual_wide.csv',[dict(year=y,**{c:round(frac[y,c],10) for c in CODES}) for y in YEARS],'Fractional counting: a publication with k categories contributes 1/k to each; annual category sums equal publication totals')
 combined=list(growth_rows)+list(field_growth)
 combined += [dict(series_type='exact_combination',series=x['combination'],**{k:x[k] for k in grow([0]*10)}) for x in all_combos]
 combined += [dict(series_type='pair_cooccurrence',series=x['pair'],**{k:x[k] for k in grow([0]*10)}) for x in pair_summary]
 combined += [dict(series_type='fractional_discipline',series=c,**grow([frac[y,c] for y in YEARS])) for c in CODES]
 fields=['series_type','series']+list(grow([0]*10))
 emit('20_all_series_growth.csv',[{k:r.get(k) for k in fields} for r in combined],'Endpoint growth and CAGR for all count series; blank denotes undefined zero-baseline growth, not zero')
 review=[r for r in papers if r['needs_review'] or r['mapping_status']!='threshold_supported']
 if review:emit('21_mapping_review_cases.csv',review,'Flagged fallback and overflow records for review, not unambiguous assignments')
 # Validation exports distinguish internal OOF from final reference evaluation.
 parent=inp.parent;metricrows=[];classrows=[]
 for filename,stage,key in [('independent_nested_cv.json','development_nested_CV','nested_metrics'),('independent_test_evaluation.json','test_reference',None)]:
  if not (parent/filename).exists():continue
  obj=json.loads((parent/filename).read_text(encoding='utf-8-sig'));m=obj[key] if key else obj
  metricrows.append(dict(stage=stage,**{k:m.get(k) for k in ['micro_precision','micro_recall','micro_F1','macro_F1','mean_jaccard','exact_match']}))
  for name,v in m['per_class'].items():classrows.append(dict(stage=stage,code=name_to_code[name],discipline=name,**{k:v.get(k) for k in ['gold_support','predicted_support','TP','FP','FN','TN','precision','recall','F1']},validation_status='no_reference_positive' if not v['gold_support'] else 'reference_available'))
 if metricrows:emit('22_model_validation_metrics.csv',metricrows,'Development OOF and reference evaluation reported separately; annotation independence depends on the actual review process')
 if classrows:emit('23_model_validation_by_discipline.csv',classrows,'Reference support and performance by category; categories without positives are not validated')
 # Algebraic checks detect double counting or missing years.
 assert sum(annual[y,'ALL'] for y in YEARS)==n
 for y in YEARS:
  assert annual[y,'ALL']==sum(annual[y,g] for g in ['SINGLE','DOUBLE','TRIPLE'])
  assert annual[y,'MULTI']==annual[y,'DOUBLE']+annual[y,'TRIPLE']
  assert sum(comb[y,'+'.join(cs)] for cs in combos)==annual[y,'ALL']
  assert math.isclose(sum(frac[y,c] for c in CODES),annual[y,'ALL'],abs_tol=1e-8)
  for c in CODES:
   assert field[y,c,'TOTAL']==field[y,c,'ONLY']+field[y,c,'INCLUDE']
   assert field[y,c,'INCLUDE']==field[y,c,'DOUBLE']+field[y,c,'TRIPLE']
 for c in CODES:
  assert sum(r['N'] for r in composition if r['code']==c)==sum(field[y,c,'INCLUDE'] for y in YEARS)
 emit('24_table_catalog.csv',catalog.copy(),'Index describing all CSV tables')
 meta=dict(N=n,years=YEARS,annual_intervals=9,input=str(inp.resolve()),input_sha256=digest(inp),
  anchors_sha256=digest(Path(a.anchors)),breadth_counts={g:sum(annual[y,g] for y in YEARS) for g in groups},
  total_label_memberships=sum(sum(field[y,c,'TOTAL'] for y in YEARS) for c in CODES),
  mapping_review_cases=len(review),all_accounting_checks_passed=True,
  definitions={'ONLY':'exactly this one formal category','INCLUDE':'this category and at least one other','TOTAL':'ONLY + INCLUDE',
   'full_count':'each paper contributes 1 to every assigned category','fractional_count':'1/k per category for a k-category paper',
   'CAGR':'((N2025/N2016)^(1/9)-1)*100; undefined for zero 2016 baseline'},
  warning='Descriptive statistics of frozen model predictions, not human-census truth. No trend significance or confidence intervals inferred.')
 meta['outputs']=[dict(file=p.name,sha256=digest(p)) for p in sorted(out.glob('*.csv'))]
 (out/'analysis_manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
 notes='# Origin plotting data\n\nCSV files use UTF-8 with BOM and English columns. Use year as X and numeric series as Y. Blank growth values are undefined, not zero. Percentage columns contain values from 0 to 100.\n\nONLY means exactly one category. INCLUDE means the category plus another category. TOTAL=ONLY+INCLUDE. Full-count disciplinary totals overlap; fractional counts use 1/k.\n\n2016 to 2025 has ten observations and nine growth intervals. Year-on-year growth=(current/previous-1)*100. Endpoint growth=(2025/2016-1)*100. CAGR=((2025/2016)**(1/9)-1)*100. Rates with a zero baseline remain blank. A share_change_pp value is a percentage-point change.\n\nExact combinations are mutually exclusive. Pair co-occurrence also includes triple-label papers, which contribute three pairs. ECT denotes the full Engineering, Computing & Technology category.\n\nUse tables 02 and 05 for breadth trends and ONLY/INCLUDE counts; 07-09 for annual disciplinary series; 12 and 15-18 for combinations; and 03, 06 and 20 for growth. No smoothing, interpolation or significance tests are performed. Fallback and overflow records remain in totals and are listed separately.\n'
 (out/'origin_data_guide.md').write_text(notes,encoding='utf-8-sig')
 summary=['# Q2 classification summary','',
  'Descriptive statistics of frozen model predictions, not publication-level established truth. No trend significance tests were performed.',
  'ONLY/INCLUDE definitions are fixed within seven categories. ECT is the full engineering/computing/technology category. No AH development positives were available; zero output does not establish absence.','',
  '## Single-, double-, triple-label and interdisciplinary publications','',
  '|Type|Total|2016|2025|Endpoint growth %|CAGR %|','|---|---:|---:|---:|---:|---:|']
 fmt=lambda v:'undefined' if v is None else f'{v:.2f}'
 for z in growth_rows:summary.append(f'|{z["series"]}|{z["total_10_years"]}|{z["start_count"]}|{z["end_count"]}|{fmt(z["growth_2016_2025_pct"])}|{fmt(z["CAGR_pct"])}|')
 summary+=['','## Disciplinary counts and growth','',
  '|Discipline|TOTAL|ONLY|INCLUDE|TOTAL growth %|ONLY growth %|INCLUDE growth %|',
  '|---|---:|---:|---:|---:|---:|---:|']
 for z in field_summary:
  summary.append(f'|{z["code"]}|{z["TOTAL_count"]}|{z["ONLY_count"]}|{z["INCLUDE_count"]}|{fmt(z["TOTAL_growth_2016_2025_pct"])}|{fmt(z["ONLY_growth_2016_2025_pct"])}|{fmt(z["INCLUDE_growth_2016_2025_pct"])}|')
 start=pct(annual[2016,'MULTI'],annual[2016,'ALL']);end=pct(annual[2025,'MULTI'],annual[2025,'ALL'])
 summary+=['',f'Interdisciplinary share: {start:.2f}% in 2016 to {end:.2f}% in 2025, a change of {end-start:.2f} percentage points; this does not establish monotonic or statistically significant growth.',
  f'Flagged fallback/overflow records: {len(review)}, included in main counts and listed in table 21.',
  'CAGR uses nine intervals. Zero-baseline growth is undefined, not zero or infinity. CSV files provide annual counts, combinations and shares.']
 (out/'q2_analysis_summary.md').write_text('\n'.join(summary)+'\n',encoding='utf-8-sig')
 print(json.dumps(meta['breadth_counts'],ensure_ascii=False));print('CSV_TABLES',len(list(out.glob('*.csv'))),'CHECKS',meta['all_accounting_checks_passed'])
 print('FIELD_SUMMARY',json.dumps([{k:r[k] for k in ['code','TOTAL_count','ONLY_count','INCLUDE_count']} for r in field_summary],ensure_ascii=False))
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',default='results/independent_selected_publications.csv');p.add_argument('--anchors',default='anchors_v2.json');p.add_argument('--out',default='results/analysis_tables')
 analyze(p.parse_args())
if __name__=='__main__':main()
