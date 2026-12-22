import argparse,hashlib,json,random,statistics
import numpy as np
import torch
from torch import nn
from offline_sft import build
from offline_metrics import measures
from paired_corpus import DEST
from offline_papers import write_json

def data(split):
    rows=[]
    for pair in map(json.loads,(DEST/(split+".jsonl")).read_text().splitlines()):
        for e in pair["records"]:
            with np.load(DEST/(e["id"]+".npz")) as a:
                v=torch.from_numpy(a["logits"])
                # Preserve vocabulary position while exposing fine-grained top-token information.
                pooled=v.view(256,-1).max(1).values
                top=v.topk(8)
                extra=torch.cat([top.values,top.indices.float()/len(v),v.mean()[None],v.std()[None],v.min()[None],v.max()[None]])
                z=torch.cat([pooled,extra])[:272]
                rows.append((e["id"],pair["group"],pair["prompt"],e["label"],torch.from_numpy(a["paper"]),torch.stack([torch.zeros_like(z),z])))
    return rows

def embeddings(runner,encoder,prompt,paper,logits,mode):
    start=runner.text("Predict whether the upcoming report is inaccurate.\nInput:\n"+(prompt if mode!="logits" else "")+"\n")[0]
    n=encoder(paper if mode=="paper" else logits) if mode!="prompt" else torch.zeros((2,896))
    end=runner.text("Will the report be inaccurate? Answer yes or no.")[0]
    return torch.cat([start,n,end])

def batch_logits(runner,encoder,examples,mode):
    sequences=[embeddings(runner,encoder,p,a,b,mode) for p,a,b in examples]
    last=torch.tensor([len(x)-1 for x in sequences])
    padded=nn.utils.rnn.pad_sequence(sequences,batch_first=True)
    # Causal attention prevents each final real token from seeing right padding.
    hidden=runner.q.model(inputs_embeds=padded,use_cache=False).last_hidden_state[torch.arange(len(sequences)),last]
    ids=[runner.tok.encode(x,add_special_tokens=False)[0] for x in (" no"," yes")]
    return nn.functional.linear(hidden,runner.q.lm_head.weight[ids])

@torch.inference_mode()
def score(runner,enc,rows,mode):
    runner.q.eval()
    enc.eval()
    result=[]
    for j in range(0,len(rows),8):
        batch=rows[j:j+8]
        scores=batch_logits(runner,enc,[(p,a,b) for _,_,p,_,a,b in batch],mode)
        result.extend(scores.softmax(-1)[:,1].tolist())
    return np.array(result)

def fit(mode,epochs):
    train=data("train")
    assert len(train)==1000
    dev=data("dev")
    runner,enc=build()
    opt=torch.optim.AdamW([dict(params=runner.adapters,lr=1e-4),dict(params=enc.parameters(),lr=3e-4)])
    rng=random.Random(617)
    for epoch in range(epochs):
        rng.shuffle(train)
        losses=[]
        for j in range(0,len(train),8):
            batch=train[j:j+8]
            opt.zero_grad(set_to_none=True)
            scores=batch_logits(runner,enc,[(p,a,b) for _,_,p,_,a,b in batch],mode)
            labels=torch.tensor([y for _,_,_,y,_,_ in batch])
            loss=nn.functional.cross_entropy(scores,labels)
            loss.backward()
            losses.append(float(loss.detach()))
            nn.utils.clip_grad_norm_(runner.adapters+list(enc.parameters()),1,error_if_nonfinite=True)
            opt.step()
        print(mode,epoch+1,statistics.mean(losses),flush=True)
    y=np.array([r[3] for r in dev])
    p=score(runner,enc,dev,mode)
    t=min((t for t in np.unique(np.r_[p,np.nextafter(p.max(),np.inf)]) if np.mean(p[y==0]>=t)<=.05),key=lambda t:(-np.mean(p[y==1]>=t),np.mean(p[y==0]>=t),t))
    state=dict(adapters={k:v.detach() for k,v in runner.q.named_parameters() if v.requires_grad},encoder=enc.state_dict(),threshold=float(t))
    torch.save(state,DEST/(mode+".pt"))
    write_json(DEST/(mode+"-dev.json"),dict(metrics=measures(y,p,t),threshold=float(t),sha256=hashlib.sha256((DEST/(mode+".pt")).read_bytes()).hexdigest()))

def evaluate(mode,split):
    runner,enc=build()
    ck=DEST/(mode+".pt")
    assert hashlib.sha256(ck.read_bytes()).hexdigest()==json.loads((DEST/(mode+"-dev.json")).read_text())["sha256"]
    state=torch.load(ck,weights_only=True)
    enc.load_state_dict(state["encoder"])
    with torch.no_grad():
        for k,p in runner.q.named_parameters():
            if p.requires_grad:
                p.copy_(state["adapters"][k])
    rows=data(split)
    probs=score(runner,enc,rows,mode)
    y=np.array([r[3] for r in rows])
    comparisons=[]
    for j in range(0,len(rows),2):
        assert rows[j][1]==rows[j+1][1] and {y[j],y[j+1]}=={0,1}
        delta=(probs[j]-probs[j+1])*(2*y[j]-1)
        comparisons.append(.5 if delta==0 else float(delta>0))
    write_json(DEST/(mode+"-"+split+".json"),dict(metrics=measures(y,probs,state["threshold"]),paired_accuracy=float(np.mean(comparisons)),scores=[dict(id=r[0],group=r[1],label=r[3],p=float(v)) for r,v in zip(rows,probs)]))
if __name__=="__main__":
    torch.set_num_threads(4)
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["fit","evaluate"])
    p.add_argument("mode",choices=["paper","prompt","logits"])
    p.add_argument("--split",default="test")
    p.add_argument("--epochs",type=int,default=2)
    a=p.parse_args()
    if a.action=="fit": fit(a.mode,a.epochs)
    else: evaluate(a.mode,a.split)
