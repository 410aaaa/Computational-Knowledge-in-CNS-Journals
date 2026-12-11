"""Q3 BERTopic: full corpus and disjoint per-discipline ONLY/INCLUDE; shared-topic Origin tables."""
import argparse,csv,json,hashlib,itertools,collections,os,time
from pathlib import Path
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('USE_TF','0')
CODES=['ABES','AH','CM','ECT','LS','PCES','SBS']
def read(p):
 csv.field_size_limit(20000000)
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,rows,fields=None):
 Path(p).parent.mkdir(parents=True,exist_ok=True)
 fields=fields or (list(rows[0]) if rows else [])
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def dump(p,z):
 def default(x):
  if hasattr(x,'item'):return x.item()
  if hasattr(x,'tolist'):return x.tolist()
  raise TypeError(type(x).__name__)
 Path(p).write_text(json.dumps(z,ensure_ascii=False,indent=2,default=default),encoding='utf-8')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def groups(rows,names):
 result={'ALL':rows}
 for code,name in zip(CODES,names):
  result[code+'_ONLY']=[r for r in rows if json.loads(r['disciplines'])==[name]]
  result[code+'_INCLUDE']=[r for r in rows if name in json.loads(r['disciplines']) and len(json.loads(r['disciplines']))>1]
 return result
def cluster_settings(c,group):
 cfg=c['clustering']
 if group=='ALL':return int(cfg['global_min_cluster_size']),int(cfg['global_min_samples'])
 return int(cfg.get('group_overrides',{}).get(group,cfg['group_min_cluster_size'])),int(cfg['group_min_samples'])

def output(root,c):return root/c.get('results_dir','results')

def context(root):
 c=json.loads((root/'q3_config.json').read_text(encoding='utf-8-sig'))
 if digest(root/'inputs/q2_publications.csv')!=c['input_sha256'] or digest(root/'anchors_v2.json')!=c['anchors_sha256']:raise ValueError('Q3 frozen input changed')
 rows=read(root/'inputs/q2_publications.csv')
 if len({r['paper_id'] for r in rows})!=len(rows):raise ValueError('Duplicate paper IDs')
 names=c['main_names']
 for r in rows:
  labs=json.loads(r['disciplines'])
  if not 1<=len(labs)<=3 or len(set(labs))!=len(labs) or not set(labs)<=set(names) or int(r['breadth'])!=len(labs):raise ValueError('Invalid Q2 classification')
 return c,rows
def initialize_groups(root,c,rows):
 valid=[r for r in rows if len(r.get('text','').strip())>c['min_text_length']]
 excluded=[r for r in rows if len(r.get('text','').strip())<=c['min_text_length']]
 save(output(root,c)/'excluded_short_text.csv',excluded,list(rows[0]))
 gs=groups(valid,c['main_names']);manifest=[]
 for name,recs in gs.items():
  manifest.append(dict(group=name,N=len(recs),status='run' if len(recs)>=c['min_group_n'] else 'skipped_small_group',
    definition='full corpus' if name=='ALL' else 'exactly this discipline' if name.endswith('_ONLY') else 'this discipline and at least one other'))
 save(output(root,c)/'group_manifest.csv',manifest)
 assert {r['paper_id'] for r in valid}=={r['paper_id'] for r in gs['ALL']}
 for code,name in zip(CODES,c['main_names']):
  only={r['paper_id'] for r in gs[code+'_ONLY']};include={r['paper_id'] for r in gs[code+'_INCLUDE']}
  assert not only&include
  assert only|include=={r['paper_id'] for r in valid if name in json.loads(r['disciplines'])}
 return valid,gs
def encode(root,c,valid):
 import numpy as np
 from sentence_transformers import SentenceTransformer
 import torch
 torch.set_num_threads(min(8,os.cpu_count() or 1))
 cache=root/c.get('cache_dir','cache');cache.mkdir(exist_ok=True)
 f=cache/'document_embeddings.npy';manifest=cache/'embedding_manifest.json'
 encoder=SentenceTransformer(c['local_embedding_model'],device='cpu',local_files_only=True)
 ids=[r['paper_id'] for r in valid]
 if f.exists() and manifest.exists():
  m=json.loads(manifest.read_text(encoding='utf-8'))
  if m['ids']!=ids or m['config_hash']!=digest(root/'q3_config.json') or m['embedding_hash']!=digest(f):raise ValueError('Embedding cache mismatch')
  E=np.load(f);print('Reused embeddings:',E.shape,flush=True)
 else:
  print('Encoding all valid publications once:',len(valid),flush=True)
  E=encoder.encode([r['text'].replace(' [SEP] ',' ') for r in valid],batch_size=32,show_progress_bar=True,convert_to_numpy=True)
  if not np.isfinite(E).all():raise ValueError('Nonfinite embeddings')
  np.save(f,E);dump(manifest,dict(ids=ids,config_hash=digest(root/'q3_config.json'),embedding_hash=digest(f),shape=E.shape,model=c['local_embedding_model']))
 return encoder,E
def topic_run(root,c,group,records,seed,encoder,E):
 import numpy as np,pandas as pd
 from bertopic import BERTopic
 from umap import UMAP
 from hdbscan import HDBSCAN
 from sklearn.feature_extraction.text import CountVectorizer
 from sklearn.metrics.pairwise import cosine_similarity
 run=output(root,c)/'topics'/group/f'seed_{seed}';done=run/'completed.json'
 if done.exists():
  z=json.loads(done.read_text(encoding='utf-8'))
  if z['config_hash']!=digest(root/'q3_config.json') or z['documents_hash']!=digest(run/'documents.csv'):raise ValueError('Completed run configuration/documents changed')
  print('Reuse:',group,seed,flush=True);return
 run.mkdir(parents=True,exist_ok=True)
 text=[r['text'].replace(' [SEP] ',' ') for r in records];is_all=group=='ALL'
 min_size,min_samples=cluster_settings(c,group)
 tm=BERTopic(embedding_model=encoder,
   umap_model=UMAP(n_neighbors=min(15,len(records)-1),n_components=5,min_dist=0.,metric='cosine',random_state=seed,n_jobs=1),
   hdbscan_model=HDBSCAN(min_cluster_size=min_size,min_samples=min_samples,prediction_data=True,core_dist_n_jobs=1),
   vectorizer_model=CountVectorizer(stop_words='english',min_df=1,max_df=1.0),
   top_n_words=15,calculate_probabilities=False,verbose=False)
 initial,prob=tm.fit_transform(text,embeddings=E)
 initial_info=tm.get_topic_info();initial_info.to_csv(run/'initial_topic_info.csv',index=False,encoding='utf-8-sig')
 # No forced topic reduction or outlier reassignment.
 assigned=[int(t) for t in tm.topics_];info=tm.get_topic_info();info.to_csv(run/'topic_info.csv',index=False,encoding='utf-8-sig')
 documents=[]
 for r,t,i in zip(records,assigned,initial):
  documents.append(dict(paper_id=r['paper_id'],year=int(r['Publication Year']),title=r.get('Article Title',''),
    disciplines=r['disciplines'],breadth=int(r['breadth']),q2_mapping_status=r.get('mapping_status',''),
    initial_topic=int(i),topic=t))
 save(run/'documents.csv',documents)
 dump(run/'topic_mapping.json',{str(int(k)):int(v) for k,v in tm.topic_mapper_.get_mappings().items()})
 topic_ids=sorted(t for t in set(assigned) if t!=-1);keywords=[];naming=[]
 for tid in topic_ids:
  words=tm.get_topic(tid) or []
  keywords.extend(dict(topic=tid,rank=j+1,word=w,c_tf_idf_weight=float(v)) for j,(w,v) in enumerate(words))
  naming.extend(dict(topic=tid,representative_text=t,expert_theme_name='',rationale='') for t in (tm.get_representative_docs(tid) or [])[:3])
 save(run/'topic_keywords.csv',keywords,['topic','rank','word','c_tf_idf_weight'])
 save(run/'theme_naming_template.csv',naming,['topic','representative_text','expert_theme_name','rationale'])
 peryear=collections.Counter((r['year'],r['topic']) for r in documents);ny=collections.Counter(r['year'] for r in documents)
 annual=[dict(year=y,topic=t,N=peryear[y,t],group_year_N=ny[y],share_pct=100*peryear[y,t]/ny[y] if ny[y] else None)
   for y in range(2016,2026) for t in sorted(set(assigned))]
 save(run/'topic_annual.csv',annual)
 if topic_ids:
  centers=np.vstack([E[np.asarray(assigned)==t].mean(0) for t in topic_ids])
  similarity=cosine_similarity(centers)
  labels=[f'Topic_{t}' for t in topic_ids]
  pd.DataFrame(similarity,index=labels,columns=labels).to_csv(run/'semantic_similarity.csv',encoding='utf-8-sig')
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  fig,ax=plt.subplots(figsize=(max(6,len(labels)*.4),max(5,len(labels)*.4)))
  im=ax.imshow(similarity,vmin=-1,vmax=1,cmap='coolwarm')
  ax.set_xticks(range(len(labels)),labels,rotation=90,fontsize=7);ax.set_yticks(range(len(labels)),labels,fontsize=7)
  fig.colorbar(im,ax=ax,label='Cosine similarity');fig.tight_layout();fig.savefig(run/'similarity.png',dpi=180);plt.close(fig)
 z=dict(group=group,seed=seed,N=len(records),min_cluster_size=min_size,min_samples=min_samples,topic_count=len(topic_ids),outlier_N=assigned.count(-1),
  outlier_fraction=assigned.count(-1)/len(records),config_hash=digest(root/'q3_config.json'),
  documents_hash=digest(run/'documents.csv'),note='Topic IDs are local to group and seed. -1 outliers retained. Theme naming requires expert interpretation; unequal group sizes preclude direct richness comparisons.')
 dump(run/'completed.json',z)
 print('Completed',group,'seed',seed,'N',len(records),'topics',len(topic_ids),'outliers',z['outlier_N'],flush=True)
def collect(root,c,gs):
 import numpy as np
 from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
 summaries=[];stability=[]
 for group,recs in gs.items():
  if len(recs)<c['min_group_n']:continue
  runs={}
  for seed in c['seeds']:
   folder=output(root,c)/'topics'/group/f'seed_{seed}'
   summaries.append(json.loads((folder/'completed.json').read_text(encoding='utf-8')))
   docs=read(folder/'documents.csv');runs[seed]={r['paper_id']:int(r['topic']) for r in docs}
  for s1,s2 in itertools.combinations(c['seeds'],2):
   ids=sorted(runs[s1]);a=np.array([runs[s1][i] for i in ids]);b=np.array([runs[s2][i] for i in ids]);keep=(a!=-1)&(b!=-1)
   stability.append(dict(group=group,seed_1=s1,seed_2=s2,N=len(ids),
    ARI_all_including_noise=adjusted_rand_score(a,b),NMI_all_including_noise=normalized_mutual_info_score(a,b),
    N_both_nonoutliers=int(keep.sum()),ARI_both_nonoutliers=adjusted_rand_score(a[keep],b[keep]) if keep.sum()>1 else None,
    NMI_both_nonoutliers=normalized_mutual_info_score(a[keep],b[keep]) if keep.sum()>1 else None))
 save(output(root,c)/'topic_run_summary.csv',summaries)
 save(output(root,c)/'seed_stability.csv',stability)
 # Shared ALL model provides a single topic vocabulary for valid cross-group comparisons.
 shared=output(root,c)/'shared_global_topics';shared.mkdir(exist_ok=True)
 for seed in c['seeds']:
  docs=read(output(root,c)/'topics/ALL'/f'seed_{seed}'/'documents.csv')
  mapping={r['paper_id']:int(r['topic']) for r in docs};tids=sorted(set(mapping.values()))
  long=[];wide=[]
  for group,recs in gs.items():
   counts=collections.Counter(mapping[r['paper_id']] for r in recs)
   for t in tids:long.append(dict(group=group,topic=t,N=counts[t],group_N=len(recs),share_pct=100*counts[t]/len(recs) if recs else None))
   for y in range(2016,2026):
    yr=[r for r in recs if int(r['Publication Year'])==y];ct=collections.Counter(mapping[r['paper_id']] for r in yr)
    wide.append(dict(group=group,year=y,group_year_N=len(yr),**{f'topic_{t}':ct[t] for t in tids}))
  save(shared/f'seed_{seed}_group_topic_counts.csv',long)
  save(shared/f'seed_{seed}_annual_counts_wide.csv',wide)
  save(shared/f'seed_{seed}_annual_share_wide.csv',[dict(group=r['group'],year=r['year'],group_year_N=r['group_year_N'],
    **{k:100*v/r['group_year_N'] if r['group_year_N'] else None for k,v in r.items() if k.startswith('topic_')}) for r in wide])
  assert sum(int(r['N']) for r in long if r['group']=='ALL')==len(docs)
 origin=output(root,c)/'Origin_tables';origin.mkdir(exist_ok=True)
 save(origin/'01_run_summary.csv',summaries)
 save(origin/'02_seed_stability.csv',stability)
 catalogs=[];global_annual=[];global_docs=[];words=[]
 for group,recs in gs.items():
  if len(recs)<c['min_group_n']:continue
  for seed in c['seeds']:
   folder=output(root,c)/'topics'/group/f'seed_{seed}'
   for row in read(folder/'topic_info.csv'):
    catalogs.append(dict(group=group,seed=seed,topic=int(row['Topic']),N=int(row['Count']),automatic_name=row['Name']))
   words.extend(dict(group=group,seed=seed,**row) for row in read(folder/'topic_keywords.csv'))
   if group=='ALL':
    global_annual.extend(dict(seed=seed,**row) for row in read(folder/'topic_annual.csv'))
    global_docs.extend(dict(seed=seed,**row) for row in read(folder/'documents.csv'))
 save(origin/'03_global_topic_catalog_all_seeds.csv',[r for r in catalogs if r['group']=='ALL'])
 save(origin/'04_global_topic_annual_long.csv',global_annual)
 save(origin/'05_global_document_assignments.csv',global_docs)
 save(origin/'06_all_group_topic_catalog.csv',catalogs)
 save(origin/'07_all_group_keywords.csv',words)
 stable_summary=[]
 for group,recs in gs.items():
  if len(recs)<c['min_group_n']:continue
  st=[r for r in stability if r['group']==group];sm=[r for r in summaries if r['group']==group]
  stable_summary.append(dict(group=group,N=len(recs),topic_count_min=min(r['topic_count'] for r in sm),
    topic_count_max=max(r['topic_count'] for r in sm),
    ARI_all_min=min(r['ARI_all_including_noise'] for r in st),
    ARI_all_max=max(r['ARI_all_including_noise'] for r in st),
    ARI_all_mean=sum(r['ARI_all_including_noise'] for r in st)/len(st),
    outlier_fraction_min=min(r['outlier_fraction'] for r in sm),outlier_fraction_max=max(r['outlier_fraction'] for r in sm)))
 save(origin/'08_group_stability_summary.csv',stable_summary)
 import shutil
 for file in shared.glob('*.csv'):shutil.copy2(file,origin/file.name)
 for seed in c['seeds']:
  for kind in ['counts','share']:
   rr=read(shared/f'seed_{seed}_annual_{kind}_wide.csv')
   save(origin/f'ALL_seed_{seed}_annual_{kind}_wide.csv',[{k:v for k,v in r.items() if k!='group'} for r in rr if r['group']=='ALL'])
 notes='# Q3 Origin data guide\n\nLocal topic IDs are specific to each group and seed. Independent Topic_0 labels are not equivalent. ONLY/INCLUDE are disjoint within a category; cross-category publications can appear in multiple disciplinary groups.\n\nALL_seed_*_annual_counts/share_wide.csv provides annual full-corpus series. shared_global_topics tables use the same ALL partition to describe group composition. Local models provide separate content analyses.\n\nOutlier label -1 remains in counts and share denominators. Blank shares indicate an empty group/year, not zero. ARI/NMI measure partition stability, not true topic accuracy. Group size and clustering settings influence topic counts. No significance tests are performed.\n\nKeywords and representative texts are automatic representations. Use theme_naming_template.csv for documented interpretive naming.\n'
 (origin/'origin_data_guide.md').write_text(notes,encoding='utf-8-sig')
 lines=['# Q3 run summary','',
  'ONLY and INCLUDE are disjoint within each Q2 category. Local models are fitted independently; the ALL model also supplies shared-topic descriptive tables.',
  'Groups below the minimum size are skipped. Outliers retain -1; no forced topic count or outlier reassignment is applied.','',
  '|Group|Seed|N|Topics excluding -1|Outliers|Outlier fraction|','|---|---:|---:|---:|---:|---:|']
 for z in summaries:lines.append(f'|{z["group"]}|{z["seed"]}|{z["N"]}|{z["topic_count"]}|{z["outlier_N"]}|{z["outlier_fraction"]:.2%}|')
 lines+=['','group_manifest.csv includes skipped groups. seed_stability.csv reports ARI/NMI with and without shared non-outlier restrictions; treating outliers as one label can affect these metrics.',
  'Topic IDs do not align across independent groups or seeds. Shared global assignments and content-based integration serve different comparison purposes.',
  'Keywords and representative texts are automatic outputs; theme_naming_template.csv supports interpretive naming, not automatically validated labels.',
  'Q3 uses predicted Q2 categories, so classification errors propagate. Topic counts also depend on sample size and clustering settings.']
 (output(root,c)/'q3_run_summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
 dump(output(root,c)/'completed_pipeline.json',dict(input_hash=c['input_sha256'],config_hash=digest(root/'q3_config.json'),
  modeled_groups=len([g for g in gs.values() if len(g)>=c['min_group_n']]),run_count=len(summaries),scope_definition='ONLY single-category; INCLUDE cross-category only',all_runs_complete=True))
def run(a):
 root=Path(__file__).resolve().parent;c,rows=context(root)
 output(root,c).mkdir(parents=True,exist_ok=True)
 valid,gs=initialize_groups(root,c,rows)
 print('Q2 input:',len(rows),'valid text:',len(valid),'groups to run:',sum(len(r)>=c['min_group_n'] for r in gs.values()),flush=True)
 encoder,E=encode(root,c,valid);pos={r['paper_id']:i for i,r in enumerate(valid)}
 for group,recs in gs.items():
  if len(recs)<c['min_group_n']:print('Skip small group',group,len(recs),flush=True);continue
  subset=E[[pos[r['paper_id']] for r in recs]]
  for seed in c['seeds']:topic_run(root,c,group,recs,seed,encoder,subset)
 collect(root,c,gs);print('Q3 completed:',output(root,c),flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__);run(parser.parse_args())
