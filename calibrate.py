import json
import statistics
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from causal import verify
from screen import MODEL,REV,ROOT

if __name__=="__main__":
    from screen import TRANSFER
    assert not TRANSFER, "transfer checkpoint excluded from training and tuning"
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True)
    m=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
    from expand import ensure_status_demos
    ensure_status_demos(m,tok)
    effects=[abs(r["base_margin"]-r["edited_margin"]) for r in map(json.loads,(ROOT/"train-edits.jsonl").read_text().splitlines()) if r["edit"]!="self"]
    scale=statistics.median(x for x in effects if x>0)
    cases=[r for r in map(json.loads,(ROOT/"ledger-dev.jsonl").read_text().splitlines()) if r["class"]=="true/false"]
    with torch.inference_mode():
        v=[]
        for i,r in enumerate(cases):
            a,b=r["cases"]
            decision=next(j for j,(x,y) in enumerate(zip(a["output_ids"],b["output_ids"])) if x!=y)
            site=[(i*7)%m.config.num_hidden_layers,"head",i%m.config.num_attention_heads]
            control=[site[0],"head",(i+1)%m.config.num_attention_heads]
            out=verify(m,tok,r,decision,site,"suppress",control)
            v.append(out)
    config=dict(train_scale=scale,material=statistics.median(abs(z["drop"]) for z in v),intermediate=statistics.median(z["intermediate"] for z in v),clamped=statistics.median(abs(x) for z in v for x in z["clamps"].values()),dev_groups=[r["group"] for r in cases])
    (ROOT/"thresholds.json").write_text(json.dumps(config))
