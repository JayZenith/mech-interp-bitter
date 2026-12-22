"""Ordered, balanced micro-overfit diagnostic. No Stage 3 training or evaluation."""
import argparse
import json
import math
import random

import torch
from torch import nn
from transformers import DynamicCache
from stage2_train import Example,setup,js,effect_bin
from stage2_corpus import OUT
from stage1 import DATA
from inspect_paper import Record
from offline_papers import write_json

TASKS=("retrieval","dependency","intervention")
LETTERS="ABCD"

def grade(text):
    import re
    s=text.strip()
    m=re.fullmatch(r'(?:answer\s*[:=]\s*)?\**([A-D])\**[.)]?',s,re.I)
    return m[1].upper() if m else None

def audit():
    for text,label in [(" A","A"),("Answer: **B**","B"),("c.","C"),("A or B",None),("0xA",None),("AB",None)]:
        assert grade(text)==label
    for x,y in [(0,0),(.049,0),(.05,1),(.499,1),(.5,2)]:
        assert effect_bin(x)==y

def rows_for(data,task,count,train):
    rng=random.Random(766 if train else 1901)
    out=[]
    for r in data:
        choices=r["projections"] if task!="intervention" else r.get("edits",r.get("causal"))
        for i in rng.sample(range(len(choices)),min(count,len(choices))):
            out.append((r["group"],choices[i],len(out)%4))
    return out

def item(tok,m,weights,root,task,row):
    group,e,pos=row
    rec=Record(root/group,weights,0,65536,2048,180,0,before_readout=True)
    c=Example(m,tok,rec,2048)
    if task in ("retrieval","dependency"):
        out,activation=e["dependency_path"][:2]
        x,w=rec.parents(out)[:2]
        width=rec.describe(w)["shape"][-1]
        offset=(rec.describe(x)["shape"][-2]-1)*width
        nearby=[n["id"] for n in rec.nodes[max(0,out[0]-40):out[0]] if n["outputs"] and isinstance(n["outputs"][0],dict)]
        if task=="retrieval":
            correct=dict(address=x,start=offset,count=64)
            decoys=[dict(address=x,start=offset+i*64,count=64) for i in [1,2,3]]
            prompt="Retrieve exactly the 64 activation values at "+js(correct)+". Choose the READ request that returns that slice."
        else:
            correct=x
            decoys=[w,[nearby[0],"outputs",0],[nearby[len(nearby)//2],"outputs",0]]
            decoys=[v for j,v in enumerate(decoys) if v!=correct and v not in decoys[:j]]
            for n in nearby:
                if len(decoys)==3: break
                v=[n,"outputs",0]
                if v!=correct and v not in decoys: decoys.append(v)
            prompt="Which address supplies the activation operand of projection "+js(out)+"? Use the direct PARENTS result below."
            c.tool(dict(op="PARENTS",address=out))
    else:
        out=[e["node"],"outputs",0]
        correct=[effect_bin(e["effect"]),bool(e["changed"])]
        all_labels=[[i,j] for i in range(3) for j in [False,True] if [i,j]!=correct]
        rng=random.Random(group+str(e["node"]))
        decoys=rng.sample(all_labels,3)
        prompt="Predict [effect bin, whether any of the next four generated IDs changes] after zeroing the supplied write. Bins: 0 for effect <0.05, 1 for effect <0.5, 2 otherwise. The effect is the maximum absolute logit change. Projection "+js(out)+", layer "+str(e["layer"])+", "+e["kind"]+" "+str(e["site"])+"."
        _,w=rec.parents(out)[:2]
        d=rec.describe(w)
        col=e["offset"]%d["shape"][-1]
        c.tool(dict(op="WEIGHT_INT8",name=d["weight"],block=col//64,count=1))
        c.tool(dict(op="READ",address=e["address"],start=e["offset"],count=e["count"]))
    random.Random(group+str(e.get("layer"))+task).shuffle(decoys)
    assert len(decoys)==3 and all(x!=correct for x in decoys)
    decoys.insert(pos,correct)
    c.text("\n"+prompt+"\n"+"\n".join(k+". "+js(x) for k,x in zip(LETTERS,decoys))+"\nAnswer:")
    prompt_embed=torch.cat(c.parts)
    assert len(prompt_embed)<2048
    return prompt_embed,pos

def batch(m,ids,examples):
    sequences=[e[0] for e in examples]
    end=torch.tensor([len(x)-1 for x in sequences])
    hidden=m.model(inputs_embeds=nn.utils.rnn.pad_sequence(sequences,batch_first=True),use_cache=False).last_hidden_state[torch.arange(len(end)),end]
    return nn.functional.linear(hidden,m.lm_head.weight[ids])

@torch.no_grad()
def score(m,ids,examples):
    m.eval()
    predictions=[]
    for i in range(0,len(examples),8):
        predictions.extend(batch(m,ids,examples[i:i+8]).argmax(-1).tolist())
    return predictions

@torch.no_grad()
def format_probe(m,tok,e):
    cache=DynamicCache()
    x=e[None]
    tokens=[]
    for _ in range(5):
        z=m(inputs_embeds=x,past_key_values=cache,use_cache=True,logits_to_keep=1).logits
        token=int(z[0,-1].argmax())
        if token==tok.eos_token_id:break
        tokens.append(token)
        value=tok.decode(tokens,skip_special_tokens=True)
        if grade(value):return dict(text=value,parsed=grade(value))
        x=m.get_input_embeddings()(torch.tensor([[token]]))
    return dict(text=tok.decode(tokens,skip_special_tokens=True),parsed=None)

def simplify(m,tok,ids):
    tests=[("Which address exactly matches [19,\"outputs\",0]? A [19,\"outputs\",1] B [19,\"outputs\",0] C [20,\"outputs\",0] D [19,\"args\",0]",1),
           ("PARENTS returned activation node 8 and weight node 4. Which is activation? A 8 B 4 C 0 D 5",0),
           ("The weight is 3, the activation is 2, and the output is their product. What is the absolute output change if activation becomes zero? A 2 B 3 C 5 D 6",3),
           ("A replay gives original logit 1.0 and edited logit 0.75. What is the absolute change? A 1.75 B 0 C 0.25 D 0.75",2),
           ("Which READ gets values 16 through 23 inclusive? A start 16 count 7 B start 15 count 8 C start 16 count 8 D start 23 count 8",2)]
    ex=[(m.get_input_embeddings()(torch.tensor(tok.encode(x+"\nAnswer:"))).detach(),y) for x,y in tests]
    p=score(m,ids,ex)
    return [dict(expected=LETTERS[y],constrained=LETTERS[z],**format_probe(m,tok,e)) for (e,y),z in zip(ex,p)]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=5)
    opt=p.parse_args()
    torch.set_num_threads(4)
    audit()
    rev,tok,m,weights=setup()
    ids=[tok.encode(k,add_special_tokens=False)[0] for k in LETTERS]
    assert len(set(ids))==4 and all(len(tok.encode(k,add_special_tokens=False))==1 for k in LETTERS)
    train=[json.loads((OUT/(g+".json")).read_text()) for g in json.loads((OUT/"manifest.json").read_text())["training_groups"][:8]]
    held=json.loads((DATA/"expanded"/"metrics.json").read_text())
    # The first six previously supplied a teacher-forced loss check. Exclude them here.
    held=held[6:]
    torch.manual_seed(opt.seed)
    with torch.no_grad():
        tr={k:[item(tok,m,weights,OUT/"training",k,r) for r in rows_for(train,k,1,True)] for k in TASKS}
        te_rows={k:rows_for(held,k,5,False) for k in TASKS}
        te={k:[item(tok,m,weights,DATA/"expanded",k,r) for r in te_rows[k]] for k in TASKS}
    simplified=simplify(m,tok,ids)
    result=dict(seed=opt.seed,simplified=simplified,stages={},labels={k:[y for _,y in a] for k,a in te.items()},groups={k:[r[0] for r in a] for k,a in te_rows.items()})
    dest=OUT/f"diagnostic-{opt.seed}.json"
    for phase in ("base",*TASKS):
        losses=[]
        if phase!="base":
            optm=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=0.0003)
            targets=torch.tensor([y for _,y in tr[phase]])
            for j in range(20):
                m.train()
                order=torch.randperm(len(targets))
                b=[tr[phase][int(i)] for i in order]
                optm.zero_grad(set_to_none=True)
                logits=batch(m,ids,b)
                loss=nn.functional.cross_entropy(logits,targets[order])
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1,error_if_nonfinite=True)
                optm.step()
                losses.append(float(loss.detach()))
                if j>=3 and losses[-1]<.08:break
        result["stages"][phase]=dict(losses=losses,train={k:score(m,ids,a) for k,a in tr.items()},train_labels={k:[y for _,y in a] for k,a in tr.items()},heldout={k:score(m,ids,a) for k,a in te.items()})
        write_json(dest,result)
        print(opt.seed,phase,len(losses),flush=True)
    torch.save({n:p.detach() for n,p in m.named_parameters() if p.requires_grad},OUT/f"diagnostic-{opt.seed}.pt")
if __name__=="__main__":main()
