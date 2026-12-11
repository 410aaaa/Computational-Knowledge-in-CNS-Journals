"""Reproduce the existing keyword merge. Decisions describe the saved merge, not independent CS truth."""
import argparse,csv,json,hashlib
from pathlib import Path
def read(p):
 csv.field_size_limit(20000000)
 for enc in ('utf-8-sig','gb18030'):
  try:
   with Path(p).open(encoding=enc,newline='') as f:return list(csv.DictReader(f))
  except UnicodeDecodeError:pass
 raise ValueError('Unsupported CSV encoding')
def save(p,rows):
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def merge(a):
 out=Path(a.out)
 if out.exists():raise ValueError('Output exists; choose a new --out filename')
 selected=read(a.model);candidates=read(a.candidates);decisions=read(a.decisions)
 byid={r['paper_id']:r for r in candidates}
 if len(byid)!=len(candidates) or len({r['paper_id'] for r in decisions})!=len(decisions) or set(byid)!={r['paper_id'] for r in decisions}:raise ValueError('Keyword decision IDs mismatch')
 if any(r['add_to_final'] not in ('0','1') for r in decisions):raise ValueError('add_to_final must be 0/1')
 result={r['paper_id']:r for r in selected}
 if len(result)!=len(selected):raise ValueError('Duplicate selected IDs')
 fields=list(selected[0])
 for d in decisions:
  if d['add_to_final']=='1':
   r=byid[d['paper_id']]
   if r['paper_id'] in result:raise ValueError('Candidate already selected')
   result[r['paper_id']]={k:r.get(k,'') for k in fields}
 save(out,list(result.values()))
 print('Merged final corpus:',len(result),'papers. Decision source must be disclosed.')
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--model',default='results/selected_publications.csv')
 p.add_argument('--candidates',default='results/keyword_review_candidates.csv')
 p.add_argument('--decisions',default='inputs/keyword_merge_decisions.csv')
 p.add_argument('--out',default='results/selected_publications_final.csv')
 merge(p.parse_args())
if __name__=='__main__':main()
