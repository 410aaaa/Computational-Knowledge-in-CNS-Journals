"""ALL-only complete-link cosine merging; preserve source assignments and outliers."""
import argparse,csv,json,hashlib,os
os.environ.setdefault('USE_TF','0')
os.environ.setdefault('HF_HUB_OFFLINE','1')
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

def read(p):
 csv.field_size_limit(20000000)
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,rows):
 if not rows:return
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def partition(sim,threshold):
 if len(sim)==1:return np.array([0])
 d=np.clip(1-sim,0,2);np.fill_diagonal(d,0)
 return fcluster(linkage(squareform(d,checks=False),method='complete'),t=1-threshold,criterion='distance')-1

def run(a):
 # Load the installed standalone transformer without importing BERTopic's
 # unrelated encoder/transformers stack; this stage never loads a model.
 import importlib.util
 package=importlib.util.find_spec('bertopic')
 transformer_path=Path(next(iter(package.submodule_search_locations)))/'vectorizers/_ctfidf.py'
 spec=importlib.util.spec_from_file_location('q3_ctfidf',transformer_path)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 ClassTfidfTransformer=module.ClassTfidfTransformer
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 root=Path(a.root).resolve();c=json.loads((root/'q3_config.json').read_text(encoding='utf-8-sig'))
 source=root/(a.results or c.get('results_dir','results'))
 out=root/a.out if a.out else source/'similarity_merged'
 if out.exists():raise ValueError('Output exists; choose a new --out. Existing results are never overwritten.')
 if not 0<=a.threshold<=1:raise ValueError('threshold must be in [0,1]')
 corpus=root/'inputs/q2_publications.csv'
 if sha(corpus)!=c['input_sha256']:raise ValueError('Frozen Q2 input hash mismatch')
 raw={r['paper_id']:r for r in read(corpus)}
 cache=root/c.get('cache_dir','cache');ep=cache/'document_embeddings.npy'
 m=json.loads((cache/'embedding_manifest.json').read_text(encoding='utf-8-sig'))
 if sha(ep)!=m['embedding_hash']:raise ValueError('Embedding hash mismatch')
 E=np.load(ep);pos={pid:i for i,pid in enumerate(m['ids'])}
 if len(pos)!=len(m['ids']) or len(pos)!=len(E):raise ValueError('Invalid embedding ID mapping')
 prepared=[]
 for seed in (a.seeds or c['seeds']):
  p=source/'topics/ALL'/f'seed_{seed}/documents.csv';docs=read(p)
  if len(docs)!=len(pos) or {d['paper_id'] for d in docs}!=set(pos):raise ValueError('Document/embedding sample mismatch')
  prepared.append((seed,p,docs))
 out.mkdir(parents=True);summaries=[];sensitivity=[];provenance=[]
 for seed,p,docs in prepared:
  X=E[[pos[d['paper_id']] for d in docs]]
  if not np.isfinite(X).all():raise ValueError('Nonfinite embeddings')
  old=np.array([int(d['topic']) for d in docs]);tids=sorted(set(old)-{-1})
  if not tids:raise ValueError('No non-outlier topics')
  sim=cosine_similarity(np.vstack([X[old==t].mean(0) for t in tids]))
  for threshold in sorted(set([.65,.70,.75,.80,.85,a.threshold])):
   sensitivity.append(dict(seed=seed,threshold=threshold,original_topics=len(tids),merged_topics=len(set(partition(sim,threshold))),outlier_N=int((old==-1).sum())))
  labels=partition(sim,a.threshold)
  clusters=sorted(set(labels),key=lambda k:min(t for t,l in zip(tids,labels) if l==k))
  rename={k:i for i,k in enumerate(clusters)};mapping={t:rename[l] for t,l in zip(tids,labels)}
  new=np.array([mapping.get(t,-1) for t in old]);assert np.array_equal(old==-1,new==-1)
  folder=out/f'seed_{seed}';folder.mkdir();newids=sorted(set(new)-{-1});allids=sorted(set(new))
  texts=[raw[d['paper_id']]['text'].replace(' [SEP] ',' ') for d in docs]
  aggregates=[' '.join(texts[i] for i in range(len(texts)) if new[i]==t) for t in allids]
  v=CountVectorizer(stop_words='english',min_df=1,max_df=1.0);counts=v.fit_transform(aggregates)
  W=ClassTfidfTransformer().fit_transform(counts);vocab=v.get_feature_names_out()
  info=[];words=[];representatives=[]
  for t in newids:
   originals=[j for j in tids if mapping[j]==t];indices=[i for i,j in enumerate(tids) if j in originals]
   pairs=[sim[i,j] for k,i in enumerate(indices) for j in indices[k+1:]]
   if pairs and min(pairs)+1e-10<a.threshold:raise AssertionError('Complete-link threshold violated')
   weights=W.getrow(allids.index(t)).toarray().ravel();top=[i for i in np.argsort(-weights,kind='stable')[:15] if weights[i]>0]
   info.append(dict(Topic=t,Count=int((new==t).sum()),Original_Topics=','.join(map(str,originals)),Keywords=json.dumps([str(vocab[i]) for i in top]),minimum_original_pair_cosine=float(min(pairs)) if pairs else None))
   words.extend(dict(topic=t,rank=k+1,word=str(vocab[i]),c_tf_idf_weight=float(weights[i])) for k,i in enumerate(top))
   members=np.flatnonzero(new==t);scores=cosine_similarity(X[members],X[members].mean(0).reshape(1,-1)).ravel()
   for rank,local in enumerate(np.argsort(-scores,kind='stable')[:3],1):
    j=members[local];r=raw[docs[j]['paper_id']]
    representatives.append(dict(topic=t,rank=rank,paper_id=docs[j]['paper_id'],original_topic=int(old[j]),title=docs[j]['title'],authors=r.get('Authors',''),year=docs[j]['year'],DOI=r.get('DOI',''),cosine_to_centroid=float(scores[local])))
  save(folder/'topic_info.csv',info);save(folder/'topic_keywords.csv',words);save(folder/'representative_documents.csv',representatives)
  save(folder/'topic_mapping.csv',[dict(original_topic=t,merged_topic=mapping.get(t,-1),Count=int((old==t).sum())) for t in sorted(set(old))])
  save(folder/'documents.csv',[dict(d,original_topic=int(t),topic=int(u)) for d,t,u in zip(docs,old,new)])
  annual=[]
  for year in range(2016,2026):
   mask=np.array([int(d['year'])==year for d in docs])
   for t in sorted(set(new)):
    n=int((mask&(new==t)).sum());annual.append(dict(year=year,topic=int(t),N=n,group_year_N=int(mask.sum()),share_pct=100*n/mask.sum() if mask.any() else None))
  save(folder/'topic_annual.csv',annual)
  centers=np.vstack([X[new==t].mean(0) for t in newids]);matrix=cosine_similarity(centers);names=[f'Topic_{t}' for t in newids]
  pd.DataFrame(matrix,index=names,columns=names).to_csv(folder/'semantic_similarity.csv',encoding='utf-8-sig')
  fig,ax=plt.subplots(figsize=(max(6,len(names)*.45),max(5,len(names)*.45)))
  im=ax.imshow(matrix,vmin=-1,vmax=1,cmap='coolwarm');ax.set_xticks(range(len(names)),names,rotation=90,fontsize=8);ax.set_yticks(range(len(names)),names,fontsize=8)
  fig.colorbar(im,ax=ax,label='Cosine similarity');fig.tight_layout();fig.savefig(folder/'similarity.png',dpi=200);plt.close(fig)
  # Same top-10 definitions as existing quality evaluation; c_v uses original
  # document tokens, not the aggregated topic documents. Outliers excluded as topics.
  from gensim.corpora import Dictionary
  from gensim.models import CoherenceModel
  tokens=[v.build_analyzer()(text) for text in texts];dictionary=Dictionary(tokens)
  topicwords=[[r['word'] for r in words if r['topic']==t and r['rank']<=10] for t in newids]
  cv=float(CoherenceModel(topics=topicwords,texts=tokens,dictionary=dictionary,coherence='c_v',processes=1,window_size=110).get_coherence())
  sets=list(map(set,topicwords));overlap=[len(x&y)/len(x|y) for i,x in enumerate(sets) for y in sets[i+1:]]
  quality=dict(c_v_mean=cv,topic_diversity=len(set().union(*sets))/sum(map(len,topicwords)),jaccard_pair_mean=float(np.mean(overlap)) if overlap else None,jaccard_pair_max=max(overlap) if overlap else None)
  (folder/'quality_metrics.json').write_text(json.dumps(quality,indent=2),encoding='utf-8')
  assert sum(z['Count'] for z in info)+int((old==-1).sum())==len(docs)
  summaries.append(dict(seed=seed,N=len(docs),original_topics=len(tids),merged_topics=len(newids),outlier_N=int((old==-1).sum()),threshold=a.threshold,**quality))
  provenance.append(dict(seed=seed,source_documents=str(p),source_sha256=sha(p)))
  print(f'seed {seed}: {len(tids)} -> {len(newids)} topics; outliers unchanged: {(old==-1).sum()}',flush=True)
 save(out/'merge_summary.csv',summaries);save(out/'threshold_sensitivity.csv',sensitivity)
 (out/'merge_manifest.json').write_text(json.dumps(dict(algorithm='complete_link_original_topic_document_centroid_cosine',threshold=a.threshold,threshold_status='exploratory; not validated optimum',input_sha256=sha(corpus),embedding_sha256=sha(ep),sources=provenance),ensure_ascii=False,indent=2),encoding='utf-8')
 print('Saved:',out)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default=str(Path(__file__).resolve().parent));p.add_argument('--results');p.add_argument('--out');p.add_argument('--threshold',type=float,default=.75);p.add_argument('--seeds',nargs='+',type=int);run(p.parse_args())
