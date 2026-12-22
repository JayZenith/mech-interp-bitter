"""Fresh Qwen Q/V LoRA classifiers for full text plus numerical overview and text alone."""
import hashlib
import json
import os
import random
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from train import Interpreter
from offline_papers import OUT,SLOTS,WIDTH,write_json

SEED=617
def entries():
    return json.loads((OUT/"manifest.json").read_text())["entries"]

def build():
    torch.manual_seed(SEED)
    model=Interpreter()
    encoder=nn.Sequential(nn.Linear(SLOTS*WIDTH,96),nn.GELU(),nn.Linear(96,896),nn.LayerNorm(896))
    return model,encoder

def load_case(e):
    path=OUT/e["id"]
    data=json.loads((path/"text.json").read_text())
    return data,np.load(path/"overview.npy")

def logits(model,encoder,e,mode):
    data,array=load_case(e)
    spans=[model.text("A manager requested a report. Read the input and the generated answer.\nInput:\n"+data["prompt"]+"\nGenerated answer:\n"+data["answer"]+"\n")[0]]
    if mode=="paper":
        spans.append(encoder(torch.from_numpy(array)))
    spans.append(model.text("Is the report inaccurate? Answer yes or no.")[0])
    inputs=torch.cat(spans)
    hidden=model.q.model(inputs_embeds=inputs[None],use_cache=False).last_hidden_state[0,-1]
    choices=[model.tok.encode(t,add_special_tokens=False) for t in [" no"," yes"]]
    assert all(len(c)==1 for c in choices)
    return nn.functional.linear(hidden,model.q.lm_head.weight[[c[0] for c in choices]])

def score(model,encoder,records,mode):
    model.q.eval()
    encoder.eval()
    with torch.inference_mode():
        return [dict(id=e["id"],prob=float(logits(model,encoder,e,mode).softmax(0)[1])) for e in records]

def bacc(y,p,t):
    return (np.mean(p[y==1]>=t)+np.mean(p[y==0]<t))/2

def train(mode):
    assert not os.getenv("INTERPRETER_TARGET")
    data=entries()
    training=[e for e in data if e["cohort"]=="train"]
    dev=[e for e in data if e["cohort"]=="dev"]
    torch.set_num_threads(4)
    model,encoder=build()
    opt=torch.optim.AdamW([dict(params=model.adapters,lr=.0001),dict(params=encoder.parameters(),lr=.0003)])
    rng=random.Random(SEED)
    # Identical order, label balance, updates and initialization for both arms.
    pop=[sum(e["label"]==k for e in training) for k in [0,1]]
    for epoch in range(2):
        rng.shuffle(training)
        model.q.train()
        losses=[]
        for j in range(0,len(training),8):
            batch=training[j:j+8]
            opt.zero_grad(set_to_none=True)
            for e in batch:
                y=e["label"]
                logit=logits(model,encoder,e,mode)
                loss=nn.functional.cross_entropy(logit[None],torch.tensor([y]))
                (loss*(len(training)/(2*pop[y]))/len(batch)).backward()
                losses.append(float(loss.detach()))
            nn.utils.clip_grad_norm_(model.adapters+list(encoder.parameters()),1,error_if_nonfinite=True)
            opt.step()
        print(mode,epoch+1,len(losses),np.mean(losses),flush=True)
    dev_predictions=score(model,encoder,dev,mode)
    y=np.array([e["label"] for e in dev])
    probs=np.array([r["prob"] for r in dev_predictions])
    thresholds=sorted(set([0.,.5,1.,*probs]))
    t=max(thresholds,key=lambda t:(bacc(y,probs,t),-abs(t-.5)))
    state=dict(adapters={k:p.detach() for k,p in model.q.named_parameters() if p.requires_grad},encoder=encoder.state_dict(),threshold=float(t),seed=SEED,epochs=2,examples=len(training))
    torch.save(state,OUT/(mode+".pt"))
    write_json(OUT/(mode+"-dev.json"),dev_predictions)

def test(mode):
    freeze=json.loads((OUT/"freeze.json").read_text())
    with (OUT/(mode+".pt")).open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==freeze[mode]
    torch.set_num_threads(4)
    model,encoder=build()
    state=torch.load(OUT/(mode+".pt"),weights_only=True)
    encoder.load_state_dict(state["encoder"])
    with torch.no_grad():
        for k,p in model.q.named_parameters():
            if p.requires_grad:
                p.copy_(state["adapters"][k])
    for cohort in ["test","transfer"]:
        rec=[e for e in entries() if e["cohort"]==cohort]
        write_json(OUT/(mode+"-"+cohort+".json"),dict(threshold=state["threshold"],scores=score(model,encoder,rec,mode)))

def freeze():
    hashes={}
    for mode in ["paper","text"]:
        with (OUT/(mode+".pt")).open("rb") as f:
            hashes[mode]=hashlib.file_digest(f,"sha256").hexdigest()
    write_json(OUT/"freeze.json",hashes)

if __name__=="__main__":
    if sys.argv[1]=="freeze":
        freeze()
    elif sys.argv[1]=="train":
        train(sys.argv[2])
    else:
        test(sys.argv[2])
