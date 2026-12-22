"""Matched Qwen3 comparison of formats for isolated numerical operations."""
import argparse
import json
import math
import random
import statistics
import torch
import numpy as np
from torch import nn
from offline_papers import write_json
from ops_corpus import OUT
from scale_train import setup,float_packet

KINDS=("matmul","attention","mlp")
FORMATS=("packed","paired","bilinear","text")
def solve(e):
    a,b=[torch.tensor(v,dtype=torch.float32) for v in e["inputs"]]
    return float((torch.nn.functional.silu(a)*b)[0] if e["kind"]=="mlp" else a@b)

def load(split):
    rows=json.loads((OUT/(split+".json")).read_text())
    for e in rows:
        assert math.isclose(solve(e),e["target"],rel_tol=4e-5,abs_tol=4e-5)
    return rows

def encode(tok,rows,bins):
    out=[]
    for e in rows:
        k=e["kind"]
        rules={"matmul":"Compute the contribution of these four coordinates to the matrix multiplication entry: sum a[i]*b[i].",
               "attention":"Compute the contribution of these four keys to the attention output: sum attention_probability[i]*value[i]. Probabilities came from the full softmax; do not renormalize them.",
               "mlp":"Compute the gated MLP channel: SiLU(a)*b, with SiLU(a)=a/(1+exp(-a))."}
        edges=bins[k]
        prompt=rules[k]+"\nOutput bin boundaries from smallest to largest: "+", ".join(f"{x:.8g}" for x in edges)+". Choose A, B, C or D, from lowest to highest.\nOperands:\n"
        context=torch.tensor(tok.encode(prompt,add_special_tokens=False))
        suffix=torch.tensor(tok.encode("\nAnswer:",add_special_tokens=False))
        label=int(np.searchsorted(edges,e["target"],side="right"))
        out.append(dict(**e,context=context,suffix=suffix,label=label))
    return out

def packets(e,a,b,mode):
    if mode=="packed":
        raw=[float_packet(a,0),float_packet(b,1)]
    elif mode=="bilinear":
        # The product is an explicit differentiable feature of the numerical
        # encoder input. Gradients still pass through the encoder and Qwen.
        raw=[float_packet([x,y,x*y],2) for x,y in zip(a,b)]
    else:
        raw=[float_packet([x,y],2) for x,y in zip(a,b)]
    limit=4 if mode in ("packed","paired") else 4
    return torch.stack(raw+[torch.zeros(448)]*(limit-len(raw)))

def batch(m,enc,tok,ids,rows,mode,condition="exact",replacements=None):
    parts=[]
    for i,e in enumerate(rows):
        a,b=e["inputs"]
        if condition=="shuffle":
            a,b=replacements[i]["inputs"]
        emb=m.get_input_embeddings()
        if mode=="text":
            if condition=="masked":
                value="a: [masked]\nb: [masked]"
            else:
                value="a: "+",".join(f"{x:.9g}" for x in a)+"\nb: "+",".join(f"{x:.9g}" for x in b)
            payload=emb(torch.tensor(tok.encode(value,add_special_tokens=False))).float()
        else:
            raw=packets(e,a,b,mode)
            payload=enc(torch.zeros_like(raw) if condition=="masked" else raw)
        parts.append(torch.cat([emb(e["context"]).float(),payload,emb(e["suffix"]).float()]))
    padded=nn.utils.rnn.pad_sequence(parts,batch_first=True)
    h=m.model(inputs_embeds=padded,use_cache=False).last_hidden_state[torch.arange(len(parts)),torch.tensor([len(p)-1 for p in parts])]
    return nn.functional.linear(h,m.lm_head.weight[ids].float()).float()

def donors(rows):
    rng=random.Random(671)
    return [rng.choice([a for a in rows if a["kind"]==e["kind"] and a["group"]!=e["group"]]) for e in rows]

@torch.inference_mode()
def evaluate(m,enc,tok,ids,rows,mode,conditions):
    m.eval()
    enc.eval()
    replaced=donors(rows)
    pred={}
    for condition in conditions:
        out=[]
        for i in range(0,len(rows),8):
            logits=batch(m,enc,tok,ids,rows[i:i+8],mode,condition,replaced[i:i+8])
            out.extend(logits.argmax(-1).tolist())
        pred[condition]=out
    return dict(groups=[e["group"] for e in rows],kinds=[e["kind"] for e in rows],labels=[e["label"] for e in rows],predictions=pred)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("format",choices=FORMATS)
    ap.add_argument("--epochs",type=int,default=1)
    opt=ap.parse_args()
    torch.set_num_threads(4)
    rev,tok,m,enc=setup("small")
    ids=[tok.encode(x,add_special_tokens=False)[0] for x in "ABCD"]
    train=load("train")
    bins={k:[float(f"{x:.8g}") for x in np.quantile([e["target"] for e in train if e["kind"]==k],[.25,.5,.75])] for k in KINDS}
    assert all(len(set(x))==3 for x in bins.values())
    items=encode(tok,train,bins)
    params=[p for p in m.parameters() if p.requires_grad]
    optim=torch.optim.AdamW([dict(params=params,lr=.00015),dict(params=enc.parameters(),lr=.0003)])
    rng=random.Random(713)
    m.train()
    out=OUT/opt.format
    out.mkdir(exist_ok=True)
    for ep in range(opt.epochs):
        rng.shuffle(items)
        losses=[]
        for i in range(0,len(items),8):
            rows=items[i:i+8]
            optim.zero_grad(set_to_none=True)
            logits=batch(m,enc,tok,ids,rows,opt.format)
            loss=nn.functional.cross_entropy(logits,torch.tensor([e["label"] for e in rows]))
            loss.backward()
            nn.utils.clip_grad_norm_(params+list(enc.parameters()),1,error_if_nonfinite=True)
            optim.step()
            losses.append(float(loss.detach()))
            if (i//8)%8==0: print(opt.format,ep+1,i+len(rows),len(items),statistics.mean(losses[-8:]),flush=True)
    torch.save(dict(revision=rev,mode=opt.format,bins=bins,encoder=enc.state_dict(),adapters={k:v.detach() for k,v in m.named_parameters() if v.requires_grad}),out/"model.pt")
    results={}
    for split in ("dev","test"):
        rows=encode(tok,load(split),bins)
        results[split]=evaluate(m,enc,tok,ids,rows,opt.format,["exact"] if split=="dev" else ["exact","masked","shuffle"])
        write_json(out/"results.json",dict(revision=rev,bins=bins,epochs=opt.epochs,training=len(items),results=results))
if __name__=="__main__":main()
