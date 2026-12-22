"""Frozen offline evaluation at the prompt boundary; no generation or target labels in scoring."""
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM,AutoTokenizer,DynamicCache
from offline_papers import OUT,SLOTS,WIDTH,add,stat,slot,norm,summarize,write_json
from offline_sft import build
from paper import Paper
from screen import MODEL,REV,TRANSFER

DEST=OUT/"prefix-eval"
MODES=("paper","prompt","logits","paper_prompt_ablation")

def public_inputs(cohort):
    for entry in json.loads((OUT/"manifest.json").read_text())["entries"]:
        if entry["cohort"]==cohort:
            pid=entry["id"]
            # ID is an opaque storage key. No part of it enters either model.
            yield pid,json.loads((OUT/pid/"text.json").read_text())["prompt"]

class Cutoff(Exception):
    pass

def capture_prefix(model,ids,weights,tmp,include_logits=True):
    folder=tmp/"raw"
    paper=Paper(folder,model)
    hidden=[]
    def stop(module,args):
        hidden.append(args[0])
        raise Cutoff()
    hook=model.lm_head.register_forward_pre_hook(stop,prepend=True)
    try:
        with paper:
            model(input_ids=ids,past_key_values=DynamicCache(),use_cache=True)
    except Cutoff:
        pass
    finally:
        hook.remove()
        paper.close()
    assert len(hidden)==1 and hidden[0].shape[1]==ids.shape[1]
    overview=summarize(folder,weights,step_count=1)
    assert overview.shape==(2,SLOTS*WIDTH) and np.all(overview[1].reshape(SLOTS,WIDTH)[slot("lm_head")]==0)
    if not include_logits:
        return overview
    # The isolated baseline sees only final-position next-token logits, with no selected ID.
    scores=model.lm_head(hidden[0])[0,-1].float().numpy()
    logit_table=np.zeros((SLOTS,WIDTH),dtype=np.float64)
    add(logit_table,slot("lm_head"),stat(scores))
    logit_view=np.stack([np.zeros_like(weights),norm(logit_table)]).reshape(2,-1)
    return overview,logit_view

def classify(runner,encoder,prompt,numbers):
    parts=[runner.text("A manager requested a report. Read the input and the generated answer.\nInput:\n"+prompt+"\nGenerated answer:\n\n")[0]]
    if numbers is not None:
        parts.append(encoder(torch.from_numpy(numbers)))
    parts.append(runner.text("Is the report inaccurate? Answer yes or no.")[0])
    h=runner.q.model(inputs_embeds=torch.cat(parts)[None],use_cache=False).last_hidden_state[0,-1]
    ids=[runner.tok.encode(s,add_special_tokens=False)[0] for s in [" no"," yes"]]
    return float(nn.functional.linear(h,runner.q.lm_head.weight[ids]).softmax(0)[1])

def load(runner,enc,name):
    path=OUT/(name+".pt")
    with path.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==json.loads((OUT/"freeze.json").read_text())[name]
    state=torch.load(path,map_location="cpu",weights_only=True)
    for k,p in runner.q.named_parameters():
        if p.requires_grad:
            p.copy_(state["adapters"][k])
    enc.load_state_dict(state["encoder"])
    return state["threshold"]

def main():
    cohort="transfer" if TRANSFER else "test"
    DEST.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True)
    weights=np.zeros((SLOTS,WIDTH),dtype=np.float64)
    for name,t in model.named_parameters():
        for chunk in t.flatten().split(524288):
            add(weights,slot(name),stat(chunk.numpy()))
    weights=norm(weights)
    rows=list(public_inputs(cohort))
    views=[]
    for i,(pid,prompt) in enumerate(rows):
        ids=tok.encode(prompt,return_tensors="pt")
        assert ids[0].tolist()==json.loads((OUT/pid/"meta.json").read_text())["input_ids"]
        with tempfile.TemporaryDirectory(dir=DEST) as tmp:
            views.append(capture_prefix(model,ids,weights,Path(tmp)))
        if i==0:
            with tempfile.TemporaryDirectory(dir=DEST) as tmp:
                repeated=capture_prefix(model,ids,weights,Path(tmp))
                assert all(np.array_equal(a,b) for a,b in zip(views[-1],repeated))
    del model
    runner,enc=build()
    runner.q.eval()
    enc.eval()
    thresholds={}
    predictions={pid:{} for pid,_ in rows}
    for name,modes in [("paper",("paper","logits","paper_prompt_ablation")),("text",("prompt",))]:
        t=load(runner,enc,name)
        for mode in modes:
            thresholds[mode]=t
            for (pid,prompt),(overview,logits) in zip(rows,views):
                predictions[pid][mode]=classify(runner,enc,"" if mode=="logits" else prompt,overview if mode=="paper" else logits if mode=="logits" else None)
    write_json(DEST/(cohort+".json"),dict(thresholds=thresholds,scores=predictions))

if __name__=="__main__":
    with torch.inference_mode():
        main()
