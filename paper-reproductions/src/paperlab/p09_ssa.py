"""P09: independent research baseline for transition-pointer sentiment dependency parsing.
Not the published SSAPointer architecture or an end-to-end SF1 implementation.
Only PyTorch standard libraries; no dependency on existing P02-P08 modules.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Sentence:
    forms: tuple[str, ...]
    arcs: tuple[tuple[int, int, str], ...]  # head, dependent (1-based), labeled
    sent_id: str = ''


def read_conllu(path: Path) -> list[Sentence]:
    """Read CoNLL-U graph data, preferring enhanced DEPS if populated.

    Standard CoNLL-U: ID FORM LEMMA UPOS XPOS FEATS HEAD DEPREL DEPS MISC.
    The enhanced DEPS field can contain multiple head:label pairs, including root 0.
    """
    lines = path.read_text(encoding='utf-8-sig').splitlines()
    out: list[Sentence] = []
    entries: list[list[str]] = []
    sid = ''
    def finish() -> None:
        nonlocal entries,sid
        if not entries:
            return
        ids = [int(cols[0]) for cols in entries]
        if ids != list(range(1,len(ids)+1)):
            raise ValueError(f'{path}: nonconsecutive token ids: {ids[:15]}')
        arcs = []
        for cols in entries:
            dep = int(cols[0])
            deps = cols[8].strip() if len(cols)>8 else '_'
            if deps not in ('','_'):
                for part in deps.split('|'):
                    if ':' not in part: raise ValueError(f'{path}: bad DEPS entry {part}')
                    h, label = part.split(':',1)
                    arcs.append((int(h),dep,label))
            else:
                h=cols[6].strip() if len(cols)>6 else '_'
                lab=cols[7].strip() if len(cols)>7 else '_'
                if h not in ('','_') and lab not in ('','_'):
                    arcs.append((int(h),dep,lab))
        n=len(entries)
        for h,d,l in arcs:
            if h<0 or h>n or d<1 or d>n or h==d or not l:
                raise ValueError(f'{path}: invalid edge {h}->{d}:{l} for sentence len {n}')
        # no duplicated arcs; ordered heads per dependent are essential to teacher forcing
        if len(arcs)!=len(set(arcs)):
            raise ValueError(f'{path}: duplicate labeled graph arc')
        out.append(Sentence(tuple(c[1] for c in entries),tuple(sorted(arcs,key=lambda x:(x[1],x[0],x[2]))),sid))
        entries=[];sid=''
    for line in lines+['']:
        line=line.strip()
        if not line:
            finish();continue
        if line.startswith('#'):
            if line.lower().startswith('# sent_id'):
                sid=line.split('=',1)[-1].strip()
            continue
        fields=line.split('\t')
        if len(fields)<8:
            raise ValueError(f'{path}: Expected >=8 CoNLL-U columns; got {len(fields)}: {line[:100]!r}')
        tokid=fields[0]
        if '-' in tokid or '.' in tokid: # multiword range or empty node
            continue
        if not tokid.isdecimal():
            raise ValueError(f'{path}: bad ID {tokid!r}')
        entries.append(fields)
    if not out:
        raise ValueError(f'{path}: empty dataset')
    if not any(s.arcs for s in out):
        raise ValueError(f'{path}: no dependency graphs found')
    return out


def action_oracle(s: Sentence) -> list[tuple[int,int,int,str|None]]:
    """For each focus, ATTACH heads in strictly increasing order; self-pointer= MOVE."""
    n=len(s.forms)
    by_dep={i:set() for i in range(1,n+1)}
    for h,d,l in s.arcs:
        if any(h==existing_h for existing_h,_ in by_dep[d]):
            raise ValueError('Multiple labels for same directed edge cannot fit this baseline')
        by_dep[d].add((h,l))
    result=[]
    for i in range(1,n+1):
        previous=-1
        for h,l in sorted(by_dep[i]):
            assert h>previous and h!=i
            result.append((i,previous,h,l))
            previous=h
        result.append((i,previous,i,None))
    return result


def build_vocab(sentences:Sequence[Sentence]):
    counts=Counter(w.lower() for s in sentences for w in s.forms)
    vocab={'<pad>':0,'<unk>':1,'<root>':2}
    for w in sorted(counts):
        if w not in vocab: vocab[w]=len(vocab)
    labels=sorted({l for s in sentences for _,_,l in s.arcs})
    if not labels:raise ValueError('No training arc labels')
    return vocab,{lab:i for i,lab in enumerate(labels)}


def tensorize(sentences:Sequence[Sentence], vocab:dict, label2id:dict):
    examples=[]
    for s in sentences:
        steps=action_oracle(s)
        examples.append({
            'ids':[vocab['<root>']]+[vocab.get(w.lower(),vocab['<unk>']) for w in s.forms],
            'steps':[(f,p,h,label2id.get(l,-1) if l is not None else -1) for f,p,h,l in steps],
            'sentence':s
        })
    return examples


def collate(items):
    bs=len(items); length=max(len(x['ids']) for x in items);actions=max(len(x['steps']) for x in items)
    ids=torch.zeros(bs,length,dtype=torch.long);lengths=[]
    focus=torch.zeros(bs,actions,dtype=torch.long);prev=torch.zeros(bs,actions,dtype=torch.long)
    gold=torch.zeros(bs,actions,dtype=torch.long);lab=torch.full((bs,actions),-1,dtype=torch.long)
    mask=torch.zeros(bs,actions,dtype=torch.bool)
    for i,x in enumerate(items):
        ids[i,:len(x['ids'])]=torch.tensor(x['ids']);lengths.append(len(x['ids']))
        for j,(f,p,h,l) in enumerate(x['steps']):
            focus[i,j]=f;prev[i,j]=p;gold[i,j]=h;lab[i,j]=l;mask[i,j]=True
    return {'ids':ids,'lengths':torch.tensor(lengths),'focus':focus,'prev':prev,
            'gold':gold,'labels':lab,'mask':mask}


class TransitionPointer(nn.Module):
    def __init__(self,vocab_size:int,num_labels:int,emb_dim=96,hidden=96,dropout=0.20):
        super().__init__()
        self.embed=nn.Embedding(vocab_size,emb_dim,padding_idx=0)
        self.rnn=nn.GRU(emb_dim,hidden,bidirectional=True,batch_first=True)
        self.key=nn.Linear(hidden*2,hidden*2,bias=False)
        self.query=nn.Linear(hidden*4,hidden*2)
        self.labeler=nn.Sequential(nn.Linear(hidden*4,hidden*2),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden*2,num_labels))
        self.dropout=nn.Dropout(dropout)
        self.scale=math.sqrt(hidden*2)

    def encode(self,ids,lengths):
        em=self.dropout(self.embed(ids))
        packed=nn.utils.rnn.pack_padded_sequence(em,lengths.cpu(),batch_first=True,enforce_sorted=False)
        out,_=self.rnn(packed)
        x,_=nn.utils.rnn.pad_packed_sequence(out,batch_first=True,total_length=ids.shape[1])
        return self.dropout(x)

    def pointer_logits(self,enc,focus,prev,lengths):
        # enc B,L,D / focus & prev B,T; prev=-1 maps to artificial root representation
        batch,t=focus.shape;dim=enc.shape[-1];L=enc.shape[1]
        fi=torch.gather(enc,1,focus.unsqueeze(-1).expand(-1,-1,dim))
        pi=torch.gather(enc,1,prev.clamp(min=0).unsqueeze(-1).expand(-1,-1,dim))
        q=torch.tanh(self.query(torch.cat([fi,pi],-1)))
        logits=torch.matmul(q,self.key(enc).transpose(1,2))/self.scale
        k=torch.arange(L,device=enc.device).view(1,1,L)
        valid=((k>prev.unsqueeze(-1))|(k==focus.unsqueeze(-1)))&(k<lengths.view(-1,1,1))
        # self pointer is always the MOVE action
        return logits.masked_fill(~valid,torch.finfo(logits.dtype).min/2)

    def batch_loss(self,batch):
        device=next(self.parameters()).device
        x={k:v.to(device) for k,v in batch.items()}
        enc=self.encode(x['ids'],x['lengths'])
        score=self.pointer_logits(enc,x['focus'],x['prev'],x['lengths'])
        ptr_loss=F.cross_entropy(score[x['mask']],x['gold'][x['mask']])
        attach=x['mask'] & (x['labels']>=0) & (x['gold']!=x['focus'])
        if attach.any():
            b,t=attach.nonzero(as_tuple=True)
            pair=torch.cat([enc[b,x['focus'][b,t]],enc[b,x['gold'][b,t]]],-1)
            label_loss=F.cross_entropy(self.labeler(pair),x['labels'][b,t])
        else: label_loss=ptr_loss.new_zeros(())
        return ptr_loss+0.5*label_loss,ptr_loss.detach(),label_loss.detach()

    @torch.no_grad()
    def decode_one(self,ids:list[int],labels:list[str],device):
        self.eval()
        tok=torch.tensor([ids],dtype=torch.long,device=device)
        enc=self.encode(tok,torch.tensor([len(ids)],device=device))
        n=len(ids)-1;arcs=[]
        for focus in range(1,n+1):
            prev=-1
            for _ in range(n+1):
                f=torch.tensor([[focus]],device=device)
                p=torch.tensor([[prev]],device=device)
                logits=self.pointer_logits(enc,f,p,torch.tensor([len(ids)],device=device))
                chosen=int(torch.argmax(logits[0,0]).item())
                if chosen==focus: break
                pair=torch.cat([enc[0,focus],enc[0,chosen]]).unsqueeze(0)
                l=labels[int(self.labeler(pair).argmax(-1).item())]
                arcs.append((chosen,focus,l));prev=chosen
            else: raise RuntimeError('Transition decoder failed to reach MOVE')
        return tuple(arcs)


def arc_micro(sentences:Sequence[Sentence], predictions:list[tuple]):
    assert len(sentences)==len(predictions)
    def measure(labeled):
        tp=pred=gold=0
        for s,p in zip(sentences,predictions):
            a=set(p if labeled else [(h,d) for h,d,l in p]); b=set(s.arcs if labeled else [(h,d) for h,d,l in s.arcs]);
            tp+=len(a & b);pred+=len(a);gold+=len(b)
        prec=tp/pred if pred else 0.;rec=tp/gold if gold else 0.
        return {'precision':prec,'recall':rec,'f1':2*prec*rec/(prec+rec) if prec+rec else 0.,
                'tp':tp,'predicted':pred,'gold':gold}
    return {'unlabeled_arc':measure(False),'labeled_arc':measure(True),
            'metric_warning':'These are dependency arc scores, NOT Sentiment Graph F1 (SF1).'}
