'Utilities for common embeddings.'
from pathlib import Path
import argparse, hashlib, json, re, sys, importlib.metadata, platform
import numpy as np
import pandas as pd
from common_reporting import Progress


class Encoder:
    def __init__(self,c,adapter,concat):
        import torch
        from transformers import AutoTokenizer
        from adapters import AutoAdapterModel
        self.torch=torch;self.c=c;self.concat=concat
        torch.manual_seed(c['seed'])
        self.device=('cuda' if torch.cuda.is_available() else 'cpu') if c['device']=='auto' else c['device']
        self.tok=AutoTokenizer.from_pretrained(c['base_model'],revision=c['base_revision'])
        self.model=AutoAdapterModel.from_pretrained(c['base_model'],revision=c['base_revision'])
        if adapter:self.model.load_adapter(adapter,revision=c['adapter_revision'],set_active=True)
        self.model.to(self.device).eval()

    def encode(self,texts):
        torch=self.torch; rows=[]
        texts=[str(t).replace(' [SEP] ',self.tok.sep_token) for t in texts]
        print(f'Encoding device: {self.device}; publications: {len(texts)}',flush=True)
        with Progress(len(texts),'Text encoding',' papers') as progress, torch.no_grad():
            for start in range(0,len(texts),self.c['batch_size']):
                batch=self.tok(texts[start:start+self.c['batch_size']],padding=True,truncation=True,
                               max_length=self.c['max_length'],return_tensors='pt',return_token_type_ids=False).to(self.device)
                hidden=self.model(**batch).last_hidden_state
                mask=batch['attention_mask'].unsqueeze(-1).to(hidden.dtype)
                mean=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
                emb=torch.cat([hidden[:,0,:],mean],dim=1) if self.concat else mean
                rows.append(emb.cpu().numpy())
                progress.update(min(self.c['batch_size'],len(texts)-start))
        if not rows:raise ValueError('No text available for encoding')
        return np.vstack(rows)


def embeddings(df,c,out,adapter,concat):
    key=hashlib.sha256(json.dumps([df.text.tolist(),c['base_model'],c['base_revision'],adapter,
            c['adapter_revision'],concat,c['max_length'],'masked_pool_v1'],ensure_ascii=False).encode()).hexdigest()
    path=out/f'embeddings_{key}.npy'
    if path.exists():
        print(f'Using cached embeddings for {len(df)} publications.',flush=True)
        return np.load(path)
    encoder=Encoder(c,adapter,concat); result=encoder.encode(df.text.tolist())
    np.save(path,result); del encoder
    return result

