"""Compare exact versus INT8 static-weight downstream edits with exact dynamic values."""
import json
import torch
from transformers import AutoModelForCausalLM
from screen import MODEL,REV
from stage1 import DATA
from paper import generate
from weight_only import OUT,WeightStore,Evidence
from weight_only_validate import read
from offline_papers import write_json

def main():
    torch.set_num_threads(4)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
    weights=dict(model.named_parameters())|dict(model.named_buffers())
    store=WeightStore()
    results=[]
    for rr in json.loads((OUT/"validation.json").read_text())["papers"]:
        folder=DATA/"expanded"/rr["group"]
        ids=torch.tensor([json.loads((folder/"meta.json").read_text())["input_ids"]])
        base,original=generate(model,ids,4)
        api=Evidence(folder,weights,store)
        for layer in [0,7,15,23,29]:
            n=next(n for n in api.paper.nodes if n["scope"]==f"model.layers.{layer}.mlp.down_proj" and n["op"]=="aten.linear.default")
            x,w=api.call(dict(op="PARENTS",address=[n["id"],"outputs",0]))[:2]
            desc=api.paper.describe(w)
            width=desc["shape"][-1]
            shape=api.paper.describe(x)["shape"]
            activation=read(api,x,(shape[-2]-1)*width,width)
            index=int(activation.abs().argmax())
            module=model.model.layers[layer].mlp.down_proj
            name=desc["weight"]
            vals=weights[name][:,index]
            est=torch.tensor([store.approximation(name,row*width+index,1)[0] for row in range(len(vals))])
            def run(column):
                def hook(_m,args,result):
                    if result.shape[-2]<=1:
                        return
                    torch.testing.assert_close(args[0][0,-1,index],activation[index],atol=0,rtol=0)
                    out=result.clone()
                    out[0,-1]-=activation[index]*column
                    return out
                h=module.register_forward_hook(hook)
                try:
                    return generate(model,ids,4)
                finally:
                    h.remove()
            exact,a=run(vals)
            approx,b=run(est)
            results.append(dict(group=rr["group"],layer=layer,index=index,exact_sequence_changes=a!=original,sequence_agreement=a==b,exact_effect=float((exact[0]-base[0]).abs().max()),effect_difference=float((exact[0]-approx[0]).abs().max())))
    write_json(OUT/"causal.json",results)
if __name__=="__main__":
    with torch.inference_mode(): main()
