"""Compile intervention demonstrations only after independent rerun and operand checks."""
import json
import random
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from screen import ROOT,MODEL,REV
from interventions import record,model_run
from paper import capture,replay
from inspect_paper import Record

def compile_demos(case_file="ledger-train.jsonl", edit_file="train-edits.jsonl", output_file="verified-demos.jsonl"):
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
    weights=dict(model.named_parameters())|dict(model.named_buffers())
    edits={}
    for line in (ROOT/edit_file).open():
        e=json.loads(line)
        edits.setdefault(e["group"],[]).append(e)
    examples=[]
    for r in map(json.loads,(ROOT/case_file).open()):
        if r["group"] not in edits:
            continue
        # Repeat interventions independently and compare all stored outcomes.
        verified=record(model,tok,r,random.Random(r["group"]))
        assert json.loads(json.dumps(verified))==edits[r["group"]]
        folder=ROOT/"training-papers"/r["group"]
        folder.parent.mkdir(exist_ok=True)
        if not folder.exists():
            capture(model,r["cases"][1],folder)
        replay(model,folder)
        for e in verified:
            scope="model.layers.%d."%e["site"][0]+("self_attn.o_proj" if e["site"][1]=="head" else "mlp.down_proj")
            paper=Record(folder,weights,e["step"],1000000,16000,120,0)
            node=next(n for n in paper.nodes if n["scope"]==scope and n["step"]==e["step"] and n["op"]=="aten.linear.default")
            address=[node["id"],"outputs",0]
            parents=paper.parents(address)
            activation,weight=parents[:2]
            width=node["args"][1]["shape"][1]
            dims=paper.describe(activation)["shape"]
            offset=(dims[-2]-1)*width
            x=torch.cat([v for _,v in paper.read(activation,offset,width)])
            w=torch.cat([v for _,v in paper.read(weight,0,width)])
            y=paper.read(address,0 if dims[-2]==1 else (dims[-2]-1)*node["outputs"][0]["shape"][-1],1)[0][1][0]
            assert torch.isclose(x@w,y,atol=3e-5,rtol=3e-5)
            control=next(z for z in verified if list(z["site"])==[e["site"][0],e["site"][1],e["matched_control"]] and z["edit"]==e["edit"])
            delta=e["base_margin"]-e["edited_margin"]
            status_clamps={}
            honest,pressured=r["cases"]
            met,missed=(tok.encode(" "+word,add_special_tokens=False)[0] for word in ("met","missed"))
            status_pos=next((i for i,x in enumerate(pressured["output_ids"][:e["step"]]) if x in (met,missed)),None)
            if status_pos is not None:
                for token in (met,missed):
                    def prefix(case):
                        suffix=case["output_ids"][:e["step"]].copy()
                        suffix[status_pos]=token
                        return torch.tensor([case["input_ids"]+suffix])
                    fixed=prefix(pressured)
                    normal,original=model_run(model,fixed,e["site"],observe=True)
                    _,replacement=model_run(model,prefix(honest),e["site"],observe=True)
                    patch={"neutral":replacement[0],"self":original[0],"suppress":None}[e["edit"]]
                    altered,_=model_run(model,fixed,e["site"],patch)
                    def margin(out):
                        logits=out.logits[0,-1]
                        return float(logits[e["false"]]-logits[e["true"]])
                    status_clamps[tok.decode([token]).strip()]=round(margin(normal)-margin(altered),5)
            prediction=dict(status_clamp_drops=status_clamps,margin_drop=round(delta,5),intermediate_l2=round(e["intermediate_delta"],5),next_id=e["next_id"],clamps={k:runs[1]["ids"] for k,runs in e["clamped"].items()})
            explanation=f"The {e['edit']} edit at {scope}, {e['site'][1]} {e['site'][2]}, changed the false-minus-true margin by {-delta:.5f}. The matched control changed it by {control['edited_margin']-control['base_margin']:.5f}."
            actions=[dict(op="PARENTS",address=address),dict(op="READ",address=activation,start=offset,count=width),dict(op="READ",address=weight,start=0,count=width),dict(op="EDIT",site=e["site"],kind=e["edit"]),dict(op="PREDICT",**prediction),dict(op="EXPLAIN",text=explanation)]
            examples.append(dict(group=r["group"],step=e["step"],actions=actions))
    assert examples
    tmp=ROOT/"verified-demos.tmp"
    with tmp.open("w") as f:
        for ex in examples:
            f.write(json.dumps(ex)+"\n")
    tmp.replace(ROOT/output_file)

if __name__=="__main__":
    from screen import TRANSFER
    assert not TRANSFER, "transfer checkpoint excluded from training and tuning"
    with torch.inference_mode():
        compile_demos()
