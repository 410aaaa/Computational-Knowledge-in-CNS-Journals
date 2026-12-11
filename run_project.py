"""Fresh Q1->Q2->Q3 orchestration. No old model, score, embedding or prediction is imported."""
import argparse,json,csv,hashlib,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(p):
 csv.field_size_limit(20000000)
 for enc in ('utf-8-sig','gb18030'):
  try:
   with Path(p).open(encoding=enc,newline='') as f:return list(csv.DictReader(f))
  except UnicodeDecodeError:pass
 raise ValueError('Unsupported CSV')
def save(p,rows):
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def call(folder,script,args=()):
 subprocess.run([sys.executable,'-B','-X','utf8',str(ROOT/folder/script),*args],cwd=ROOT/folder,check=True)
def q2_prepare():
 out=ROOT/'Q2/work';source=out/'dataset';selected=ROOT/'Q1/results/selected_publications_final.csv'
 rows=read(selected);byid={r['paper_id']:r for r in rows}
 if len(byid)!=len(rows):raise ValueError('Duplicate Q1 final IDs')
 dev=read(ROOT/'Q2/inputs/development_labels.csv');definition=load(ROOT/'Q2/inputs/split_definition.json')
 if {r['paper_id'] for r in dev}!=set(definition['development_ids']):raise ValueError('Development IDs mismatch')
 required=set(definition['development_ids']+definition['test_ids'])
 if not required<=set(byid):raise ValueError('New Q1 selection excludes existing development/test IDs; expert labels and split must be reviewed. No records silently reinserted.')
 if set(definition['development_ids'])&set(definition['test_ids']):raise ValueError('Development/test overlap')
 if out.exists():
  m=load(out/'input_manifest.json')
  if any(m.get(k)!=v for k,v in {'q1_final_sha256':sha(selected),'development_sha256':sha(ROOT/'Q2/inputs/development_labels.csv'),'split_definition_sha256':sha(ROOT/'Q2/inputs/split_definition.json'),'anchors_sha256':sha(ROOT/'Q2/anchors_v2.json'),'encoding_config_sha256':sha(ROOT/'Q2/encoding_config.json')}.items()):raise ValueError('Prepared inputs changed; use new experiment')
  print('Q2 source already prepared; continuing with identical inputs.');return
 source.mkdir(parents=True)
 # Normalize Q1 data once, retaining all rows and columns.
 save(source/'corpus.csv',rows);shutil.copy2(ROOT/'Q2/inputs/development_labels.csv',source/'development_adjudication.csv')
 split=dict(development_ids=definition['development_ids'],test_ids=[],
  excluded_prior_ids=sorted(set(definition['excluded_prior_ids']+definition['test_ids'])&set(byid)-set(definition['development_ids'])),
  corpus_hash=sha(source/'corpus.csv'),N=len(rows),seed=20261201,
  note='Historical test IDs excluded from future sampling. Test labels are not used for development. Existing labels/splits reused for rerun, not a fresh validation claim.')
 dump(source/'split.json',split)
 dump(out/'input_manifest.json',dict(q1_final_sha256=sha(selected),development_sha256=sha(ROOT/'Q2/inputs/development_labels.csv'),
  split_definition_sha256=sha(ROOT/'Q2/inputs/split_definition.json'),anchors_sha256=sha(ROOT/'Q2/anchors_v2.json'),encoding_config_sha256=sha(ROOT/'Q2/encoding_config.json'),N=len(rows),note='No saved old score, embedding, model or prediction imported.'))
 print('Q2 prepared',len(rows),'newly selected papers.')
def q2_score():
 q2_prepare()
 import numpy as np,torch
 from sklearn.metrics.pairwise import cosine_similarity
 from transformers import AutoTokenizer
 from adapters import AutoAdapterModel
 sys.path.insert(0,str(ROOT/'Q2'))
 import q2_validated as b
 import q2_encoding_compare as old
 from common_reporting import Progress
 source=ROOT/'Q2/work/dataset';rows=read(source/'corpus.csv');schema=load(ROOT/'Q2/anchors_v2.json')
 names=list(schema['categories']);texts=[r['text'] for r in rows];anchors=[schema['categories'][n]['anchor_text'] for n in names]
 config=load(ROOT/'Q2/encoding_config.json');scores_root=ROOT/'Q2/work/scores'
 device='cuda' if config['device']=='auto' and torch.cuda.is_available() else 'cpu'
 torch.manual_seed(config['seed']);tok=AutoTokenizer.from_pretrained(config['base_model'],revision=config['base_revision'])
 model=AutoAdapterModel.from_pretrained(config['base_model'],revision=config['base_revision']).to(device).eval()
 def encode(items,mean=False):
  chunks=[]
  with Progress(len(items),'Q2 encode','texts') as progress,torch.no_grad():
   for start in range(0,len(items),config['batch_size']):
    batch=tok([str(t).replace(' [SEP] ',tok.sep_token) for t in items[start:start+config['batch_size']]],padding=True,truncation=True,max_length=config['max_length'],return_tensors='pt',return_token_type_ids=False).to(device)
    hidden=model(**batch).last_hidden_state
    if mean:
     mask=batch['attention_mask'].unsqueeze(-1).to(hidden.dtype);v=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
    else:v=hidden[:,0,:]
    chunks.append(v.cpu().numpy());progress.update(len(batch['input_ids']))
  return np.vstack(chunks)
 def write_scores(candidate,A,E,extra):
  folder=scores_root/candidate;folder.mkdir(parents=True,exist_ok=True)
  for n in ['corpus.csv','split.json']:shutil.copy2(source/n,folder/n)
  sims=cosine_similarity(A,E)
  b.save(folder/'scores.csv',[dict(paper_id=r['paper_id'],**{'similarity_'+n:float(sims[i,j]) for j,n in enumerate(names)}) for i,r in enumerate(rows)])
  b.dump(folder/'score_manifest.json',dict(corpus_hash=sha(folder/'corpus.csv'),anchors_hash=sha(ROOT/'Q2/anchors_v2.json'),
   scores_hash=sha(folder/'scores.csv'),config=config,**extra))
  b.checked_scores(folder);print('Computed fresh',candidate,'scores.',flush=True)
 def cached(candidate):
  folder=scores_root/candidate
  if not (folder/'score_manifest.json').exists():return False
  if sha(source/'corpus.csv')!=load(folder/'score_manifest.json')['corpus_hash']:raise ValueError('Score corpus mismatch')
  b.checked_scores(folder);print('Reused newly generated score checkpoint:',candidate);return True
 if not cached('baseline'):
  model.set_active_adapters(None)
  write_scores('baseline',encode(texts,True),encode(anchors,True),dict(pooling='masked_mean',adapter=None))
 if not (cached('proximity') and cached('query_proximity')):
  for role,repo in [('paper','allenai/specter2'),('anchor','allenai/specter2_adhoc_query')]:
   folder=old.download_proximity_adapter(repo,config['adapter_revision'],ROOT/'Q2/work'/('adapter_'+role))
   model.load_adapter(str(folder.resolve()),load_as=role,set_active=False)
  def activate(role):
   model.set_active_adapters(role)
   if model.active_adapters is None or role not in model.active_adapters.flatten():raise ValueError('Adapter not active')
  activate('paper');paper=encode(texts)
  if not cached('proximity'):write_scores('proximity',paper,encode(anchors),dict(pooling='cls',adapter='allenai/specter2'))
  if not cached('query_proximity'):
   activate('anchor');write_scores('query_proximity',paper,encode(anchors),dict(pooling='cls',paper_adapter='allenai/specter2',anchor_adapter='allenai/specter2_adhoc_query'))
def q2_setup():
 sys.path.insert(0,str(ROOT/'Q2'))
 import argparse,q2_score_calibration as old,q2_independent_disciplines as current
 source=ROOT/'Q2/work/dataset';bridge=ROOT/'Q2/work/calibration_source'
 if bridge.exists():old.context(bridge)
 else:old.setup(argparse.Namespace(out=str(bridge),source=str(source),scores_root=str(ROOT/'Q2/work/scores'),seed=20261201,folds=3,enable_three_labels=False))
 current.setup(argparse.Namespace(source=str(bridge),out=str(ROOT/'Q2/results'),threshold_objective='binary_macro_F1'))
def replay_test():
 sys.path.insert(0,str(ROOT/'Q2'))
 import q2_independent_disciplines as m
 out=ROOT/'Q2/results';m.frozen(out)
 if (out/'fresh_test_split.json').exists():raise ValueError('Reference test already attached')
 definition=load(ROOT/'Q2/inputs/split_definition.json')
 labels=read(ROOT/'Q2/inputs/test_reference_labels.csv')
 if {r['paper_id'] for r in labels}!=set(definition['test_ids']):raise ValueError('Historical test IDs mismatch')
 shutil.copy2(ROOT/'Q2/inputs/test_reference_labels.csv',out/'final_test_adjudication.csv')
 dump(out/'fresh_test_split.json',dict(test_ids=definition['test_ids'],frozen_model_hash=sha(out/'independent_frozen_model.json'),
  note='Reused previously viewed expert reference for historical rerun, NOT a new blinded independent test. Labels attached only after model freeze.'))
 dump(out/'historical_test_reuse_notice.json',dict(status='historical_reference_replay',no_new_independent_test_claim=True))
 print('Attached historical expert reference; do not describe as a new independent test.')
def q3_prepare(seeds):
 source=ROOT/'Q2/results/independent_selected_publications.csv';root=ROOT/'Q3'
 if (root/'q3_config.json').exists():raise ValueError('Q3 already prepared')
 rows=read(source)
 if not rows:raise ValueError('No Q2 output')
 (root/'inputs').mkdir(exist_ok=True);(root/'results').mkdir(exist_ok=True)
 shutil.copy2(source,root/'inputs/q2_publications.csv')
 c=load(root/'q3_config_template.json');c.update(seeds=seeds,input_sha256=sha(source),anchors_sha256=sha(root/'anchors_v2.json'))
 cache=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots'
 local=next((p for p in cache.glob('*') if (p/'modules.json').exists()),None)
 if local is None:raise ValueError('Cache all-MiniLM-L6-v2 locally before Q3')
 c['local_embedding_model']=str(local);dump(root/'q3_config.json',c)
 dump(root/'Q2_input_provenance.json',dict(source=str(source),sha256=sha(source),note='Fresh Q2 rerun classifications.'))
def status():
 for p in ['Q1/inputs/train_labeled.xlsx','Q1/inputs/corpus_2016_2025.xlsx','Q1/inputs/keyword_merge_decisions.csv','Q2/inputs/development_labels.csv','Q2/inputs/test_reference_labels.csv','Q2/inputs/split_definition.json']:
  if not (ROOT/p).is_file():raise FileNotFoundError(p)
 print('Raw inputs and labels ready. No old results/models/caches are required.')
 print('Existing output directories:',[q for q in ['Q1/results','Q2/results','Q2/work','Q3/results','Q3/cache'] if (ROOT/q).exists()])
def main():
 actions=['status','all','q1-train','q1-predict','q1-merge','q1-audit','q2-prepare','q2-score','q2-setup','q2-cv','q2-freeze','q2-replay-test','q2-evaluate','q2-report','q2-apply','q2-analyze','q3-prepare','q3-run','q3-quality']
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=actions);p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44]);a,extra=p.parse_known_args()
 if a.action=='all':
  if extra:p.error('all takes only --seeds; historical labels are reused as explicitly documented in README')
  for action in actions[2:]:
   if action=='q1-audit':continue
   cmd=[sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),action]
   if action=='q3-prepare':cmd+=['--seeds',*[str(x) for x in a.seeds]]
   print('\n=== '+action+' ===',flush=True);subprocess.run(cmd,cwd=ROOT,check=True)
  return
 if a.action=='status':status();return
 if a.action in ['q2-prepare','q2-score','q2-setup','q2-replay-test']:
  if extra:p.error('Unexpected arguments')
  globals()[a.action.replace('-','_') if a.action!='q2-replay-test' else 'replay_test']();return
 if a.action=='q3-prepare':q3_prepare(a.seeds);return
 if a.action.startswith('q1-'):
  script={'q1-train':'Q1_1_train_and_nested_validation.py','q1-predict':'Q1_2_predict_and_draw_audit_sample.py','q1-merge':'merge_keyword_results.py','q1-audit':'Q1_3_evaluate_completed_audit.py'}[a.action]
  call('Q1',script,extra);return
 if a.action=='q2-analyze':call('Q2','analyze_q2_origin.py',extra);return
 if a.action.startswith('q2-'):call('Q2','q2_independent_disciplines.py',[a.action[3:],'--out','results',*extra]);return
 if a.action=='q3-run':call('Q3','q3_pipeline.py',extra)
 if a.action=='q3-quality':call('Q3','q3_evaluate_quality.py',extra)
if __name__=='__main__':main()
