"""Bounded free-running evaluation with tool actions chosen by Qwen."""
import json
import torch
from transformers import DynamicCache
from stage2_train import Example,setup,make,effect_bin
from stage2_corpus import OUT
from stage1 import DATA
from inspect_paper import Record,BudgetExceeded
from offline_papers import write_json

def free(c,steps=6,limit=80):
    actions=[]
    cache=DynamicCache()
    consumed=0
    answer=None
    for _ in range(steps):
        pending=torch.cat(c.parts)[None,consumed:]
        generated=[]
        parsed=None
        consumed=c.length
        for i in range(limit):
            scores=c.model(inputs_embeds=pending,past_key_values=cache,use_cache=True,logits_to_keep=1).logits
            token=int(scores[0,-1].argmax())
            if token==c.tok.eos_token_id:break
            emb=c.model.get_input_embeddings()(torch.tensor([token])).detach()
            pending=emb[None]
            generated.append(token)
            text=c.tok.decode(generated,skip_special_tokens=True)
            start=text.find("{")
            if start>=0:
                try:
                    parsed,_=json.JSONDecoder().raw_decode(text[start:])
                    break
                except json.JSONDecodeError:
                    pass
        if not isinstance(parsed,dict):
            actions.append(dict(text=c.tok.decode(generated),error="no JSON object"))
            break
        if parsed.get("op") not in ("READ","PARENTS","WEIGHT_INT8"):
            answer=parsed
            break
        row={"call":parsed}
        actions.append(row)
        # Flush the last sampled token to the cache before inserting the tool reply.
        c.model(inputs_embeds=pending,past_key_values=cache,use_cache=True,logits_to_keep=1)
        c.text("Tool result\n")
        try:
            c.tool(parsed)
            row["accepted"]=True
        except (ValueError,KeyError,IndexError,TypeError,BudgetExceeded) as e:
            row["error"]=str(e)
            break
        c.text("\nAssistant\n")
    return actions,answer

def main():
    torch.set_num_threads(4)
    revision,tok,m,w=setup()
    m.eval()
    dev=json.loads((DATA/"expanded"/"metrics.json").read_text())[:4]
    state=torch.load(OUT/"weight-only-sft.pt",map_location="cpu",weights_only=True)
    assert state["architecture"]=="static-int8-exact-dynamic" and state["revision"]==revision
    rows=[]
    for stage in ["base","sft"]:
        if stage=="sft":
            for name,p in m.named_parameters():
                if p.requires_grad: p.copy_(state["adapters"][name])
        for i,r in enumerate(dev):
            typ,key=("projection","projections") if i<2 else ("edit","causal")
            item=r[key][i]
            rec=Record(DATA/"expanded"/r["group"],w,0,2**20,16000,180,0,before_readout=True)
            reference=make(rec,m,tok,typ,item)
            # The first context part is the fixed instruction. The second is the task.
            c=Example(m,tok,Record(DATA/"expanded"/r["group"],w,0,2**20,16000,180,0,before_readout=True),4096)
            for x in reference.parts[:2]: c.append(x)
            actions,answer=free(c)
            out=item["dependency_path"][0] if typ=="projection" else [item["node"],"outputs",0]
            parents=rec.parents(out)
            calls=[x["call"] for x in actions if x.get("accepted")]
            parent_ok=any(x["op"]=="PARENTS" and x["address"]==out for x in calls)
            if typ=="projection":
                dim=rec.describe(parents[1])["shape"][-1]
                offset=(rec.describe(parents[0])["shape"][-2]-1)*dim
                expected=[(parents[0],offset,dim),(parents[1],0,dim)]
            else:
                expected=[(item["address"],item["offset"],item["count"])]
            retrieval_ok=all(any(x["op"]=="READ" and x["address"]==z and x["start"]<=offset and x["start"]+x["count"]>=offset+count for x in calls) for z,offset,count in expected)
            answer_ok=False
            if isinstance(answer,dict):
                if typ=="projection":
                    v=answer.get("dot")
                    answer_ok=isinstance(v,(int,float)) and abs(v-item["output"])<=.015
                else:
                    answer_ok=answer.get("effect_bin")==effect_bin(item["effect"]) and answer.get("four_token_sequence_changes")==item["changed"]
            rows.append(dict(group=r["group"],stage=stage,task=typ,parents_correct=parent_ok,operand_addresses_retrieved=retrieval_ok,prediction_correct=answer_ok,actions=actions,answer=answer))
            write_json(OUT/"free-running.json",rows)
            print(stage,r["group"],flush=True)
if __name__=="__main__":
    with torch.inference_mode():main()
