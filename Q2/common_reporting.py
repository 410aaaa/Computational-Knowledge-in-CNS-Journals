"""Console-only progress and run summaries; no changes to model decisions."""
import sys
import time
from pathlib import Path
import numpy as np

class Progress:
    def __init__(self,total,description,unit=' items',stream=None):
        self.total=total;self.description=description;self.unit=unit
        self.stream=stream if stream is not None else sys.stderr
        self.current=0;self.start=time.perf_counter();self.last=0
        self.terminal=bool(getattr(self.stream,'isatty',lambda:False)())
    def __enter__(self):
        self.draw(force=True);return self
    def update(self,n=1):
        self.current+=n;self.draw()
    def draw(self,force=False):
        now=time.perf_counter()
        if not force and (not self.terminal or now-self.last<.2):return
        fraction=min(self.current/max(self.total,1),1.)
        elapsed=now-self.start
        eta=elapsed*(self.total-self.current)/self.current if self.current else 0
        bar='#'*int(24*fraction)+'-'*(24-int(24*fraction))
        line=f'{self.description} [{bar}] {fraction:6.1%} {self.current}/{self.total}{self.unit} | elapsed {elapsed:.0f}s'
        if self.current and self.current<self.total:line+=f' | remaining {eta:.0f}s'
        self.stream.write(('\r' if self.terminal else '')+line+('   ' if self.terminal else '\n'))
        self.stream.flush();self.last=now
    def __exit__(self,exc_type,exc,tb):
        self.draw(force=True)
        if self.terminal:self.stream.write('\n');self.stream.flush()
        if exc_type:self.stream.write(f"""{self.description} did not finish; see the exception.
""")

def value(x):
    return 'N/A' if x is None else f'{x:.4f}'

def metric_line(name,m):
    cm=np.asarray(m['confusion_matrix']);acc=np.trace(cm)/cm.sum() if cm.sum() else None
    return f"{name:<12} Accuracy={value(acc)} Precision={value(m['precision'])} Recall={value(m['recall'])} F1={value(m['F1'])} AUC={value(m['AUC'])}"

def training_summary(c,out,df,report,fold_rows,params,ts,selection,elapsed):
    lines=['Q1_1 training and nested cross-validation completed',
        f'Training publications: {len(df)}; positive: {int(df.gold.eq(1).sum())}; negative: {int(df.gold.eq(0).sum())}.',
        f"Validation: {c['outer_folds']} outer folds, {c['inner_folds']} inner folds; {len(c['model_candidates'])} XGBoost candidates per round.",
        'Outer test-fold results (model):']
    for r in fold_rows:
        if r['method']=='model':lines.append(metric_line(f"Fold {r['fold']+1}",r)+f" threshold={r['threshold']:.6f}")
    lines.append('Outer-fold mean and standard deviation (model):')
    for name in ['precision','recall','F1','AUC']:
        a=[r[name] for r in fold_rows if r['method']=='model' and r[name] is not None]
        lines.append(f'  {name}: {np.mean(a):.4f} ± {np.std(a,ddof=1) if len(a)>1 else 0.:.4f}' if a else f'  {name}: N/A')
    lines.append('Pooled out-of-fold predictions (not the mean of fold metrics):')
    for m in ['model','tfidf','keywords']:lines.append(metric_line(m,report[m]))
    lines.extend(['hybrid is identical to model and is not repeated; keywords is a diagnostic baseline.',
        f"Model confusion matrix [[TN,FP],[FN,TP]]: {report['model']['confusion_matrix']}",
        f"Final parameters: {params}",f"Frozen model threshold: {ts['model']:.6f}; development precision target: {c['target_precision']:.1%}"])
    chosen=selection['candidates'][selection['chosen_candidate']]['selection']
    lines.append('The development threshold-selection target was met.' if chosen['target_met'] else 'The development target was not met; automatic inclusion is disabled.')
    if chosen['target_met']:lines.append(f"Development OOF Precision={value(chosen['precision'])} Recall={value(chosen['recall'])}; these are not independent test results.")
    lines.extend(['Training/development performance does not replace an independent corpus audit. Q1_1 does not screen the full corpus.',
        f'Elapsed: {elapsed:.1f}s; output directory: {out}', 'Next: run Q1_2 to predict the complete corpus.'])
    text='\n'.join(lines);print('\n'+text,flush=True)
    Path(out,'q1_1_run_summary.txt').write_text(text+'\n',encoding='utf-8')

def prediction_summary(out,df,threshold,elapsed,audit_created,audit_n=0):
    n=len(df);selected=int(df.hybrid_pred.eq(1).sum());review=int(df.needs_manual_review.sum())
    counts=df.selection_source.value_counts()
    lines=['Q1_2 publication screening completed',f'Cleaned publications predicted: {n}.',
        f'Automatically selected: {selected} ({selected/n:.2%}).',
        f"Selected: model only {int(counts.get('model_only',0))}; both model and keywords {int(counts.get('both',0))}.",
        f'Model-negative keyword candidates for review: {review} (not automatically included).',
        f'Not automatically included: {n-selected}, including pending candidates; other excluded records: {n-selected-review}.',
        f'Frozen model threshold: {threshold:.6f}.',
        f'Audit sample generated: {audit_n} publications.' if audit_created else 'Audit not generated: non-training records did not form two nonempty prediction strata.',
        'Independent reference labels are unavailable at this stage; corpus accuracy, precision and recall cannot be reported.',
        f'Elapsed: {elapsed:.1f}s; output directory: {out}',
        'Selected: selected_publications.csv; review candidates: keyword_review_candidates.csv']
    if threshold>1:lines.append('Development precision target not met; automatic inclusion disabled. Inspect final_development_selection.json.')
    text='\n'.join(lines);print('\n'+text,flush=True)
    Path(out,'q1_2_run_summary.txt').write_text(text+'\n',encoding='utf-8')
