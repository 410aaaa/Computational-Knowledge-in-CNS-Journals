'Utilities for common keywords.'
import re
import warnings
import numpy as np

RULE_VERSION = 'explicit_computing_terms_v2_20261122'


HIGH = re.compile(r'\blarge[ -]+language[ -]+models?\b', re.I)
MEDIUM = re.compile(
    r'\b(?:machine[ -]+learning|deep[ -]+learning|natural[ -]+language[ -]+processing|'
    r'computer[ -]+vision|artificial[ -]+intelligence|artificial[ -]+neural[ -]+networks?|'
    r'convolutional[ -]+neural[ -]+networks?|deep[ -]+neural[ -]+networks?|'
    r'graph[ -]+neural[ -]+networks?|bayesian[ -]+neural[ -]+networks?|'
    r'deep[ -]+reinforcement[ -]+learning)\b', re.I)

TRANSFORMER = re.compile(
    r'\b(?:vision[ -]+transformers?|generative[ -]+pre[ -]?trained[ -]+transformers?|'
    r'self[ -]+attention(?:[ -]+based)?[ -]+transformers?|'
    r'transformer[ -]+based[ -]+language[ -]+models?)\b', re.I)
AMBIGUOUS = {
    'llm_abbrev': re.compile(r'\bLLMs?\b', re.I),
    'nlp_abbrev': re.compile(r'\bNLP\b', re.I),
    'ai_abbrev': re.compile(r'(?<!\w)A\.?I\.?(?!\w)', re.I),
    'transformer_unspecified': re.compile(r'\btransformers?\b', re.I),
    'neural_network_unspecified': re.compile(r'\bneural[ -]+networks?\b', re.I),
    
    'reinforcement_learning_unspecified': re.compile(r'\breinforcement[ -]+learning\b', re.I),
}
LEGACY_HIGH = re.compile(r'\b(?:large language models?|llms?|transformers?)\b',re.I)
LEGACY_MEDIUM = re.compile(r'\b(?:deep learning|neural networks?|machine learning|natural language processing|nlp|computer vision|reinforcement learning|ai)\b',re.I)


def normalize_text(value):
    if value is None or (isinstance(value,(float,np.floating)) and np.isnan(value)):
        return ''
    text=str(value)
    return re.sub(r'\s+',' ',text.translate(str.maketrans({'‐':'-','‑':'-','–':'-','—':'-','−':'-'}))).strip()


def extract_context(text,match,window=80):
    return text[max(0,match.start()-window):min(len(text),match.end()+window)].strip()


def unique_sorted(items):
    
    return sorted({str(x).lower() for x in items})


def keywords(texts,policy='conservative',return_details=False,context_window=80):
    if policy not in ['conservative','conservative_v2','legacy']:
        raise ValueError('policy must be conservative, conservative_v2 or legacy')
    if isinstance(texts,str):
        raise TypeError('Pass a text list or Series, not a single string; use [text] for one document')
    if policy=='legacy':
        warnings.warn('Legacy rules explicitly selected; do not describe them as the conservative policy.',UserWarning,stacklevel=2)
    scores=[];hits=[];details=[]
    for value in texts:
        
        text=str(value) if policy=='legacy' else normalize_text(value)
        high=list((LEGACY_HIGH if policy=='legacy' else HIGH).finditer(text))
        low=list((LEGACY_MEDIUM if policy=='legacy' else MEDIUM).finditer(text))
        if policy!='legacy':low+=list(TRANSFORMER.finditer(text))
        valid=high+low;spans=[(m.start(),m.end()) for m in valid]
        ambiguous=[]
        for kind,pattern in AMBIGUOUS.items():
            for match in pattern.finditer(text):
                
                if any(start<=match.start() and match.end()<=end for start,end in spans):continue
                ambiguous.append({'type':kind,'keyword':match.group(),
                                  'context':extract_context(text,match,context_window)})
        score=.9 if high else .75 if low else 0.
        valid_hits=unique_sorted(m.group() for m in valid)
        scores.append(score);hits.append('; '.join(valid_hits))
        details.append({'valid_hits':valid_hits,
            'valid_contexts':[{'keyword':m.group(),'context':extract_context(text,m,context_window)} for m in valid],
            'ambiguous_hits':unique_sorted(item['keyword'] for item in ambiguous),
            'ambiguous_contexts':ambiguous,'policy':policy,'score':score,
            'rule_version':RULE_VERSION if policy!='legacy' else 'legacy_original',
            'needs_context_review':bool(ambiguous),
            'note':'A keyword match is term evidence, not a reference label; ambiguity flags do not establish exclusion.'})
    result=np.asarray(scores,dtype=float)
    return (result,hits,details) if return_details else (result,hits)


def source(m,k,t):
    m=np.asarray(m,dtype=float);k=np.asarray(k,dtype=float)
    if m.shape!=k.shape:raise ValueError('Model and keyword score arrays must have identical shapes')
    return np.select([(m>=t)&(k>=t),(m>=t)&(k<t),(m<t)&(k>=t)],
                     ['both','model_only','keyword_only'],default='neither')


def analyze_keywords(texts,threshold=.75):
    
    texts=list(texts)
    a,ah,ad=keywords(texts,'conservative',True)
    b,bh,bd=keywords(texts,'legacy',True)
    return {'conservative_scores':a,'conservative_hits':ah,'conservative_details':ad,
            'conservative_labels':a>=threshold,'legacy_scores':b,'legacy_hits':bh,
            'legacy_details':bd,'legacy_labels':b>=threshold,
            'changed_labels':(a>=threshold)!=(b>=threshold)}


def rules_fingerprint():
    'Utilities for common keywords.'
    import hashlib
    from pathlib import Path
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
