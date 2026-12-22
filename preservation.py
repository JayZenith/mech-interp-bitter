"""Paired masked linear coordinate reconstruction under explicit byte budgets."""
import json
import math
import re
import time
import torch
from inspect_paper import embed_read
from reinforce import Episode
from train import Interpreter
from screen import ROOT

def evaluate(runner,x,w,site,seed):
    result=[]
    for shuffled in [False,True]:
        perm=torch.randperm(len(x),generator=torch.Generator().manual_seed(seed))
        xv=x[perm] if shuffled else x
        # The projection output, aliases, and descendants have no representation here.
        streams={("source","activation"):[xv],("source","weight"):[w]}
        overview=runner.enc.overview(streams)
        for budget in [512,16384]:
            for mode in ["overview","directed","oracle"]:
                ep=Episode(runner,overview)
                ep.text("Reconstruct the dot product from the operands. Give a decimal number.\n")
                used=0
                next_block=[0,0]
                read=[]
                while mode!="overview" and used+256<=budget and min(next_block)*64<len(x):
                    if mode=="oracle":
                        which=int(next_block[1]<next_block[0])
                    else:
                        choice=ep.choose("Inspect next block",["answer","activation","weight"])
                        if choice==0:
                            break
                        which=choice-1
                    start=next_block[which]*64
                    values=(w if which else xv)[start:start+64]
                    if not len(values):
                        break
                    ep.append(embed_read(site,1,which,start,values)[None])
                    read.append([which,start,len(values)])
                    used+=values.numel()*4
                    next_block[which]+=1
                ep.text("\nDot product =")
                ids=runner.q.generate(inputs_embeds=torch.cat(ep.parts)[None],max_new_tokens=12,do_sample=False,use_cache=True,pad_token_id=runner.tok.eos_token_id)
                text=runner.tok.decode(ids[0],skip_special_tokens=True)
                match=re.match(r"\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",text)
                value=float(match[1]) if match else None
                truth=float(xv@w)
                result.append(dict(mode=mode,budget=budget,bytes=used,reads=read,shuffled=shuffled,truth=truth,prediction=value,raw=text,error=None if value is None else abs(value-truth)))
    return result
