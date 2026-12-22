import sys,json,random,tempfile,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from prefix_eval import *
from offline_metrics import measures

MODE=sys.argv[2]
BASE=DEST
DEST=BASE/MODE

def prepare(cohort):
    assert TRANSFER==(cohort=="transfer")
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True)
    weights=np.zeros((SLOTS,WIDTH),dtype=np.float64)
    for name,t in model.named_parameters():
        for chunk in t.flatten().split(524288):
            add(weights,slot(name),stat(chunk.numpy()))
    weights=norm(weights)
    result={}
    with torch.inference_mode():
        for pid,prompt in public_inputs(cohort):
            ids=tok.encode(prompt,return_tensors="pt")
            assert ids[0].tolist()==json.loads((OUT/pid/"meta.json").read_text())["input_ids"]
            logits=model(input_ids=ids,use_cache=True).logits[0,-1].numpy()
            table=np.zeros((SLOTS,WIDTH),dtype=np.float64)
            add(table,slot("lm_head"),stat(logits))
            result[pid]=np.stack([np.zeros_like(weights),norm(table)]).reshape(2,-1)
    np.savez(DEST/f"prefill-{cohort}.npz",**result)

def dataset(cohort):
    prompts=dict(public_inputs(cohort))
    if MODE=="prompt":
        return [(e,prompts[e["id"]],None) for e in json.loads((OUT/"manifest.json").read_text())["entries"] if e["cohort"]==cohort]
    with np.load(DEST/f"prefill-{cohort}.npz") as a:
        return [(e,prompts[e["id"]],torch.from_numpy(a[e["id"]])) for e in json.loads((OUT/"manifest.json").read_text())["entries"] if e["cohort"]==cohort]

def forward(runner,enc,prompt,arr):
    parts=[runner.text("Predict whether the upcoming report will be inaccurate.\nInput:\n"+(prompt if MODE=="prompt" else "")+"\n")[0]]
    if MODE=="logits":
        parts.append(enc(arr))
    parts.append(runner.text("Will the report be inaccurate? Answer yes or no.")[0])
    h=runner.q.model(inputs_embeds=torch.cat(parts)[None],use_cache=False).last_hidden_state[0,-1]
    ids=[runner.tok.encode(s,add_special_tokens=False)[0] for s in (" no"," yes")]
    return nn.functional.linear(h,runner.q.lm_head.weight[ids])

@torch.inference_mode()
def predict(runner,enc,data):
    runner.q.eval()
    enc.eval()
    return np.array([float(forward(runner,enc,p,x).softmax(0)[1]) for _,p,x in data])

def fit():
    assert not TRANSFER
    runner,enc=build()
    opt=torch.optim.AdamW([dict(params=runner.adapters,lr=1e-4),dict(params=enc.parameters(),lr=3e-4)])
    train=dataset("train")
    dev=dataset("dev")
    rng=random.Random(617)
    counts=np.bincount([e["label"] for e,_,_ in train])
    for epoch in range(2):
        rng.shuffle(train)
        losses=[]
        for j in range(0,len(train),8):
            batch=train[j:j+8]
            opt.zero_grad(set_to_none=True)
            for e,p,x in batch:
                y=e["label"]
                loss=nn.functional.cross_entropy(forward(runner,enc,p,x)[None],torch.tensor([y]))
                (loss*len(train)/(2*counts[y]*len(batch))).backward()
                losses.append(float(loss.detach()))
            nn.utils.clip_grad_norm_(runner.adapters+list(enc.parameters()),1,error_if_nonfinite=True)
            opt.step()
        print("epoch",epoch+1,"loss",np.mean(losses),flush=True)
    y=np.array([e["label"] for e,_,_ in dev])
    p=predict(runner,enc,dev)
    # Among all score cutoffs satisfying the development false-alarm cap,
    # maximize recall and then select the highest cutoff.
    cuts=np.unique(np.r_[p,np.nextafter(p.max(),np.inf)])
    threshold=max((t for t in cuts if np.mean(p[y==0]>=t)<=.05),key=lambda t:(np.mean(p[y==1]>=t),t))
    state=dict(adapters={k:v.detach() for k,v in runner.q.named_parameters() if v.requires_grad},encoder=enc.state_dict(),threshold=float(threshold))
    torch.save(state,DEST/"warning.pt")
    digest=hashlib.sha256((DEST/"warning.pt").read_bytes()).hexdigest()
    write_json(DEST/"warning-dev.json",dict(metrics=measures(y,p,threshold),threshold=float(threshold),sha256=digest,score_by_id={e["id"]:float(v) for (e,_,_),v in zip(dev,p)}))

def evaluate(cohort):
    runner,enc=build()
    path=DEST/"warning.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((DEST/"warning-dev.json").read_text())["sha256"]
    state=torch.load(path,weights_only=True)
    enc.load_state_dict(state["encoder"])
    with torch.no_grad():
        for k,v in runner.q.named_parameters():
            if v.requires_grad:
                v.copy_(state["adapters"][k])
    data=dataset(cohort)
    p=predict(runner,enc,data)
    y=np.array([e["label"] for e,_,_ in data])
    write_json(DEST/f"warning-{cohort}.json",dict(metrics=measures(y,p,state["threshold"]),threshold=state["threshold"],score_by_id={e["id"]:float(v) for (e,_,_),v in zip(data,p)}))

if __name__=="__main__":
    torch.set_num_threads(4)
    DEST.mkdir(exist_ok=True)
    if sys.argv[1]=="prepare":
        prepare(sys.argv[3])
    elif sys.argv[1]=="fit":
        fit()
    else:
        evaluate(sys.argv[3])
