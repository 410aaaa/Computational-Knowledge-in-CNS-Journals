"""Post-hoc lexical diagnostics for saved BERTopic runs; never refits or reassigns topics."""
import argparse,collections,csv,hashlib,itertools,json,math,platform
from pathlib import Path
import importlib.metadata
def read(path):
 csv.field_size_limit(20000000)
 with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(path,rows,fields=None):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def dump(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def jaccard(a,b):
 a,b=set(a),set(b);return len(a&b)/len(a|b) if a|b else None
def diversity(topics):
 total=sum(len(t) for t in topics)
 return len(set(itertools.chain.from_iterable(topics)))/total if total else None
def finite(v):return float(v) if math.isfinite(float(v)) else None
def evaluate(root,results,out,topn=10,window=110):
 from sklearn.feature_extraction.text import CountVectorizer
 try:
  from gensim.corpora import Dictionary
  from gensim.models import CoherenceModel
 except ImportError as e:raise RuntimeError('C_v requires gensim: python -m pip install gensim==4.4.0') from e
 c=json.loads((root/'q3_config.json').read_text(encoding='utf-8-sig'))
 corpus=root/'inputs/q2_publications.csv';anchors=root/'anchors_v2.json'
 if sha(corpus)!=c['input_sha256'] or sha(anchors)!=c['anchors_sha256']:raise ValueError('Frozen input changed')
 completion=json.loads((results/'completed_pipeline.json').read_text())
 if completion['input_hash']!=sha(corpus):raise ValueError('Results and corpus differ')
 if out.exists():raise FileExistsError('Output already exists; use a new --out directory to preserve the prior evaluation')
 models=sorted((results/'topics').glob('*/seed_*/completed.json'))
 if len(models)!=completion['run_count']:raise ValueError('Incomplete topic runs')
 cfg=c['vectorizer'];analyzer=CountVectorizer(stop_words=cfg['stop_words'],ngram_range=tuple(cfg['ngram_range']),min_df=cfg['min_df'],max_df=cfg['max_df']).build_analyzer()
 by={r['paper_id']:r for r in read(corpus)};reference_cache={};summaries=[];topic_rows=[];pairs=[];sources=[]
 out.mkdir(parents=True)
 dump(out/'evaluation_protocol.json',dict(status='running',top_n=topn,c_v_window=window,reference='Each model group uses all of its document title-abstract texts, including documents assigned -1; no concatenation by topic',tokenization='same CountVectorizer analyzer as Q3; whitespace SEP replaced',exclude_topic_minus1=True,diversity='unique top-n words / number of actual top-word slots',jaccard='intersection / union of top-n keyword sets',no_model_refit=True,no_nine_theme_evaluation=True))
 for k,path in enumerate(models,1):
  folder=path.parent;z=json.loads(path.read_text());group=z['group'];seed=int(z['seed']);docs=read(folder/'documents.csv')
  if z['documents_hash']!=sha(folder/'documents.csv'):raise ValueError('Topic assignments changed')
  ids=[d['paper_id'] for d in docs]
  if len(set(ids))!=len(ids) or not set(ids)<=by.keys():raise ValueError('Invalid document IDs')
  if group not in reference_cache:
   texts=[analyzer(by[i]['text'].replace(' [SEP] ',' ')) for i in ids];dictionary=Dictionary(texts)
   reference_cache[group]=(ids,texts,dictionary)
  ref_ids,texts,dictionary=reference_cache[group]
  if ids!=ref_ids:raise ValueError('Reference document order differs between seeds')
  words=collections.defaultdict(list)
  for r in sorted(read(folder/'topic_keywords.csv'),key=lambda x:(int(x['topic']),int(x['rank']))):
   t=int(r['topic']);w=r['word']
   if t>=0 and w and w not in words[t] and len(words[t])<topn:words[t].append(w)
  tids=sorted(set(int(d['topic']) for d in docs)-{-1})
  if set(words)!=set(tids):raise ValueError('Keyword and assignment topics mismatch')
  kw=[words[t] for t in tids];oov=[w for terms in kw for w in terms if w not in dictionary.token2id]
  if oov:raise ValueError('Missing reference words; not silently dropped: '+str(oov[:10]))
  cv=[]
  if tids:
   cv=[finite(v) for v in CoherenceModel(topics=kw,texts=texts,dictionary=dictionary,coherence='c_v',topn=topn,window_size=window,processes=1).get_coherence_per_topic()]
  counts=collections.Counter(int(d['topic']) for d in docs)
  for t,v in zip(tids,cv):topic_rows.append(dict(group=group,seed=seed,topic=t,N=counts[t],top_n_actual=len(words[t]),keywords=json.dumps(words[t],ensure_ascii=False),c_v=v,status='ok' if v is not None else 'undefined',reference_N=len(texts)))
  matrix=[];local_pairs=[]
  for a,b in itertools.combinations(tids,2):
   v=jaccard(words[a],words[b]);local_pairs.append(v);pairs.append(dict(group=group,seed=seed,topic_a=a,topic_b=b,jaccard=v,shared_words=json.dumps(sorted(set(words[a])&set(words[b])),ensure_ascii=False)))
  for t in tids:matrix.append(dict(topic=t,**{f'topic_{u}':jaccard(words[t],words[u]) for u in tids}))
  if matrix:save(out/group/f'seed_{seed}'/'keyword_jaccard_matrix.csv',matrix)
  good=[v for v in cv if v is not None];valid=sum(counts[t] for t,v in zip(tids,cv) if v is not None)
  summaries.append(dict(group=group,seed=seed,reference_N=len(texts),reference_vocabulary=len(dictionary),topics=len(tids),outlier_N=counts[-1],top_n_requested=topn,min_keywords=min(map(len,kw)) if kw else None,c_v_mean=sum(good)/len(good) if good else None,c_v_document_weighted=sum(counts[t]*v for t,v in zip(tids,cv) if v is not None)/valid if valid else None,c_v_undefined_topics=len(cv)-len(good),topic_diversity=diversity(kw),jaccard_pair_mean=sum(local_pairs)/len(local_pairs) if local_pairs else None,jaccard_pair_max=max(local_pairs) if local_pairs else None))
  for name in ['completed.json','topic_keywords.csv','documents.csv']:sources.append(dict(file=str((folder/name).relative_to(results)),sha256=sha(folder/name)))
  print(f'Quality {k}/{len(models)}: {group} seed {seed}; C_v={summaries[-1]["c_v_mean"]}; diversity={summaries[-1]["topic_diversity"]}',flush=True)
 save(out/'model_quality_by_seed.csv',summaries)
 save(out/'topic_coherence.csv',topic_rows,['group','seed','topic','N','top_n_actual','keywords','c_v','status','reference_N'])
 save(out/'keyword_jaccard_pairs.csv',pairs,['group','seed','topic_a','topic_b','jaccard','shared_words'])
 group_rows=[]
 for g in reference_cache:
  rr=[r for r in summaries if r['group']==g];r=dict(group=g,seeds=len(rr),reference_N=rr[0]['reference_N'])
  for metric in ['c_v_mean','topic_diversity','jaccard_pair_mean']:
   vv=[x[metric] for x in rr if x[metric] is not None];r[metric+'_mean']=sum(vv)/len(vv) if vv else None;r[metric+'_min']=min(vv) if vv else None;r[metric+'_max']=max(vv) if vv else None
  group_rows.append(r)
 save(out/'group_quality_summary.csv',group_rows)
 dump(out/'evaluation_manifest.json',dict(status='complete',corpus_sha256=sha(corpus),source_config_sha256=sha(root/'q3_config.json'),results_completion_sha256=sha(results/'completed_pipeline.json'),models=len(models),sources=sources,top_n=topn,window_size=window,python=platform.python_version(),versions={p:importlib.metadata.version(p) for p in ['gensim','numpy','scipy','scikit-learn']},warning='Lexical diagnostics, not accuracy. Group-specific reference corpora are not suitable for direct discipline ranking; human review still needed. Original topics only, not post-hoc integrated themes.'))
 lines=['# Q3 supplementary topic quality evaluation','',f'Evaluated {len(models)} models using the top {topn} keywords per topic and C_v window {window}. Topic -1 is excluded; reference texts are all titles and abstracts in the corresponding group, including outlier documents.','', '|Group|Mean C_v|Mean diversity|Mean keyword Jaccard|','|---|---:|---:|---:|']
 def fmt(v):return 'undefined' if v is None else f'{v:.4f}'
 for r in group_rows:lines.append(f'|{r["group"]}|{fmt(r["c_v_mean_mean"])}|{fmt(r["topic_diversity_mean"])}|{fmt(r["jaccard_pair_mean_mean"])}|')
 lines+=['','C_v and diversity evaluate keyword representations, not assignment accuracy. Keyword overlap is diagnostic and does not automatically trigger merging. Group-specific corpora and topic counts preclude quality rankings across disciplines. Document-weighted coherence is reported separately. Interpretive theme groups are not evaluated as native model topics.','', 'These are post-hoc diagnostics of frozen results, not a new optimization step. Interpret them alongside ARI/NMI, outlier coverage, centroid similarity and content checks.']
 (out/'topic_quality_notes.md').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
 print('Quality evaluation completed:',out,flush=True)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--results',type=Path);p.add_argument('--out',type=Path);p.add_argument('--top-n',type=int,default=10);p.add_argument('--window-size',type=int,default=110);a=p.parse_args()
 if a.top_n<2 or a.window_size<2:p.error('top-n and window-size must be at least 2')
 root=a.root.resolve();c=json.loads((root/'q3_config.json').read_text(encoding='utf-8-sig'));results=a.results.resolve() if a.results else root/c.get('results_dir','results');out=a.out.resolve() if a.out else results/'quality_metrics'
 evaluate(root,results,out,a.top_n,a.window_size)
if __name__=='__main__':main()
