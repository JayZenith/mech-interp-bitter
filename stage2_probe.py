"""Teacher-supplied evidence diagnostic with constrained outcome choices."""
import itertools
import json
import math
import statistics
import torch
from stage2_train import setup,make,js,effect_bin
from stage2_corpus import OUT
from stage1 import DATA
from inspect_paper import Record
from offline_papers import write_json

def choices(model,tok,c,answers):
    prefix=torch.cat(c.parts[:-1])
    ids=[torch.tensor(tok.encode(js(a)+"\n",add_special_tokens=False)) for a in answers]
    sequences=[torch.cat([prefix,model.get_input_embeddings()(t)]) for t in ids]
    padded=torch.nn.utils.rnn.pad_sequence(sequences,batch_first=True)
    hidden=model.model(inputs_embeds=padded,use_cache=False).last_hidden_state
    scores=[]
    for i,t in enumerate(ids):
        lp=model.lm_head(hidden[i,len(prefix)-1:len(prefix)-1+len(t)]).log_softmax(-1)
        scores.append(float(lp[torch.arange(len(t)),t].sum()))
    return scores

def run():
    torch.set_num_threads(4)
    rev,tok,m,w=setup()
    m.eval()
    data=json.loads((DATA/"expanded"/"metrics.json").read_text())
    state=torch.load(OUT/"weight-only-sft.pt",weights_only=True)
    assert state["architecture"]=="static-int8-exact-dynamic" and state["revision"]==rev
    options=[dict(effect_bin=b,four_token_sequence_changes=t) for b,t in itertools.product(range(3),[False,True])]
    records=[]
    for phase in ("base","sft"):
        if phase=="sft":
            for name,p in m.named_parameters():
                if p.requires_grad:p.copy_(state["adapters"][name])
        for i,r in enumerate(data):
            item=r["causal"][(i*7)%len(r["causal"])]
            rec=Record(DATA/"expanded"/r["group"],w,0,2**20,16000,120,0,before_readout=True)
            c=make(rec,m,tok,"edit",item)
            scores=choices(m,tok,c,options)
            truth=options.index(dict(effect_bin=effect_bin(item["effect"]),four_token_sequence_changes=item["changed"]))
            pred=max(range(len(scores)),key=scores.__getitem__)
            records.append(dict(stage=phase,group=r["group"],label=truth,prediction=pred,scores=scores))
    counts={phase:sum(r["label"]==r["prediction"] for r in records if r["stage"]==phase) for phase in ("base","sft")}
    majority=max(sum(r["label"]==i for r in records if r["stage"]=="base") for i in range(6))
    write_json(OUT/"oracle-evidence.json",dict(correct=counts,majority=majority,groups=len(data),options=options,records=records))
if __name__=="__main__":
    with torch.inference_mode():run()
