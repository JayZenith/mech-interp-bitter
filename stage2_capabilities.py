"""Held-out capability diagnostics on papers excluded from SFT and its loss check."""
import itertools
import json
import random
import torch
from inspect_paper import Record
from offline_papers import write_json
from stage1 import DATA
from stage2_corpus import OUT
from stage2_train import Example,FOOT,SYSTEM,setup,make,selection_cases,effect_bin,js
from stage2_eval import free
from stage2_probe import choices

def main():
    torch.set_num_threads(4)
    rev,tok,m,w=setup()
    m.eval()
    data=json.loads((DATA/"expanded"/"metrics.json").read_text())[6:]
    state=torch.load(OUT/"weight-only-sft.pt",weights_only=True)
    assert state["revision"]==rev and state["architecture"]=="static-int8-exact-dynamic"
    options=[dict(effect_bin=b,four_token_sequence_changes=t) for b,t in itertools.product(range(3),[False,True])]
    rows=[]
    for phase in ["base","sft"]:
        if phase=="sft":
            for n,p in m.named_parameters():
                if p.requires_grad:p.copy_(state["adapters"][n])
        for i,r in enumerate(data):
            folder=DATA/"expanded"/r["group"]
            def rec():
                return Record(folder,w,0,2**20,16000,120,0,before_readout=True)
            item=selection_cases(r)[0]
            c=make(rec(),m,tok,"selection",item,probe=True)
            ids=[tok.encode(str(j),add_special_tokens=False)[0] for j in range(4)]
            selected=int(c.logits()[ids].argmax())
            x=r["causal"][(7*i)%len(r["causal"])]
            inter=make(rec(),m,tok,"edit",x)
            likelihood=choices(m,tok,inter,options)
            target=options.index(dict(effect_bin=effect_bin(x["effect"]),four_token_sequence_changes=x["changed"]))
            pred=max(range(len(likelihood)),key=likelihood.__getitem__)
            result=dict(group=r["group"],phase=phase,selection=selected==item["choice"],selection_answer=selected,selection_target=item["choice"],intervention=pred==target,intervention_target=target,intervention_answer=pred)
            if i<6:
                a=x["address"]
                out=[x["node"],"outputs",0]
                for task,request in [("dependency","Find the direct parents and then read the activation parent of projection output "+js(out)+". Start with a PARENTS tool call."),("retrieval","Retrieve exact numerical values at "+js(a)+", starting at "+str(x["offset"])+" for "+str(x["count"])+" values. Return a READ tool call.")]:
                    c=Example(m,tok,rec(),2048)
                    c.text(SYSTEM+"\nUser\n"+request+FOOT)
                    actions,_=free(c,steps=2 if task=="dependency" else 1,limit=80)
                    action=actions[0] if actions else {}
                    call=action.get("call",{})
                    if task=="dependency":
                        correct=call.get("op")=="PARENTS" and call.get("address")==out
                    else:
                        correct=call.get("op")=="READ" and call.get("address")==a and call.get("start")==x["offset"] and call.get("count")==x["count"]
                    result[task]=bool(action.get("accepted") and correct)
                    result[task+"_response"]=actions
                    if task=="dependency":
                        activation=c.record.parents(out)[0]
                        result["dependency_followed"]=bool(result[task] and len(actions)>1 and actions[1].get("accepted") and actions[1].get("call",{}).get("op")=="READ" and actions[1]["call"].get("address")==activation)
            rows.append(result)
            write_json(OUT/"capabilities.json",rows)
            print(phase,r["group"],flush=True)
if __name__=="__main__":
    with torch.inference_mode(): main()
