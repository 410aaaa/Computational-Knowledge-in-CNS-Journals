"""Empirical development precision constraint, not a corpus guarantee."""
import math
POLICY_VERSION='precision_first_v2'
def choose_threshold(y,s,target=.95,minimum=10):
    y=list(y);s=[float(v) for v in s]
    if not y or len(y)!=len(s) or any(v not in (0,1) for v in y):raise ValueError('Invalid binary labels')
    if not 0<target<=1 or minimum<1:raise ValueError('Invalid target/support')
    if any(not math.isfinite(v) or not 0<=v<=1 for v in s):raise ValueError('Invalid scores')
    ranked=sorted(zip(s,y),reverse=True);curve=[];tp=n=i=0;total=sum(y)
    while i<len(ranked):
        t=ranked[i][0]
        while i<len(ranked) and ranked[i][0]==t:
            tp+=ranked[i][1];n+=1;i+=1
        curve.append(dict(threshold=t,precision=tp/n,recall=tp/total if total else 0.,predicted_positive=n))
    supported=[r for r in curve if r['predicted_positive']>=minimum]
    valid=[r for r in supported if r['precision']>=target]
    if valid:return dict(max(valid,key=lambda r:(r['recall'],r['precision'],r['threshold'])),target_met=True),curve
    best=max(supported,key=lambda r:(r['precision'],r['recall'])) if supported else None
    return dict(threshold=1.000001,precision=None,recall=0.,predicted_positive=0,target_met=False,best_available=best),curve

def rank_candidate(info):
    if info['target_met']:return (1,info['recall'],info['precision'])
    best=info.get('best_available') or {}
    return (0,best.get('precision',0.),best.get('recall',0.))

def decision(m,k,t):return int(m>=t),int(m<t and k>=.65)
