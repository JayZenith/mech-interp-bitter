"""Small encoder controls for operand alignment, independent of Qwen."""
import json
import random
import numpy as np
import torch
from torch import nn
from offline_papers import write_json
from ops_train import KINDS,load

def features(e,mode,force=None):
    a,b=[torch.tensor(v,dtype=torch.float32) for v in (force or e)["inputs"]]
    if mode=="bilinear":
        x=torch.stack([a,b,a*b],-1).flatten()
    else:
        x=torch.cat([a,b])
    return x

def run():
    torch.set_num_threads(2)
    train,test=load("train"),load("test")
    out={}
    for kind in KINDS:
        t=[e for e in train if e["kind"]==kind]
        h=[e for e in test if e["kind"]==kind]
        cuts=np.quantile([e["target"] for e in t],[.25,.5,.75])
        target=torch.tensor(np.searchsorted(cuts,[e["target"] for e in t],side="right"))
        labels=torch.tensor(np.searchsorted(cuts,[e["target"] for e in h],side="right"))
        out[kind]={}
        for mode in ("raw","bilinear"):
            torch.manual_seed(2137)
            x=torch.stack([features(e,mode) for e in t])
            mu=x.mean(0)
            std=x.std(0).clamp_min(1e-6)
            m=nn.Sequential(nn.Linear(x.shape[1],64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,4))
            opt=torch.optim.AdamW(m.parameters(),lr=.003)
            for _ in range(300):
                opt.zero_grad()
                l=nn.functional.cross_entropy(m((x-mu)/std),target)
                l.backward()
                opt.step()
            rng=random.Random(592)
            d=[rng.choice([b for b in h if b["group"]!=a["group"]]) for a in h]
            with torch.inference_mode():
                a=m((torch.stack([features(e,mode) for e in h])-mu)/std).argmax(1)
                b=m((torch.stack([features(e,mode,v) for e,v in zip(h,d)])-mu)/std).argmax(1)
            out[kind][mode]=dict(exact=int((a==labels).sum()),shuffled=int((b==labels).sum()),n=len(h))
    from ops_corpus import OUT
    write_json(OUT/"encoder-probe.json",out)
if __name__=="__main__":run()
