"""Check whether intervention answers depend on numeric embedding lanes."""
import random
import torch

from stage2_diagnose import item,rows_for,score
from stage2_train import setup
from stage2_corpus import OUT
from stage1 import DATA
from offline_papers import write_json
import json

def ablate(m,ids,rows):
    baseline=score(m,ids,rows)
    stripped=[]
    shuffled=[]
    rng=random.Random(181)
    for e,y in rows:
        # All tool embeddings are explicitly zero-padded through lane 1024.
        mask=(e[:,608:]==0).all(1)
        assert mask.any() and not mask.all()
        z=e.clone()
        z[mask]=0
        stripped.append((z,y))
        x=e.clone()
        operands=x[mask].clone()
        for value in operands:
            perm=rng.sample(range(64),64)
            value[:64]=value[:64][perm]
            # Shuffle the corresponding original-byte lanes together, where applicable.
            if value[96:352].any():
                value[96:352]=value[96:352].reshape(64,4)[perm].flatten()
        x[mask]=operands
        shuffled.append((x,y))
    labels=[y for _,y in rows]
    outputs=dict(exact=baseline,zero_numeric=score(m,ids,stripped),shuffle_numeric=score(m,ids,shuffled))
    return {k:sum(p==y for p,y in zip(v,labels)) for k,v in outputs.items()}

def main():
    torch.set_num_threads(4)
    rev,tok,m,w=setup()
    ids=[tok.encode(k,add_special_tokens=False)[0] for k in "ABCD"]
    train=[json.loads((OUT/(g+".json")).read_text()) for g in json.loads((OUT/"manifest.json").read_text())["training_groups"][:8]]
    held=json.loads((DATA/"expanded"/"metrics.json").read_text())[6:]
    domains={name:[item(tok,m,w,root,"intervention",r) for r in rows_for(source,"intervention",n,name=="train")] for name,source,root,n in [("train",train,OUT/"training",1),("heldout",held,DATA/"expanded",5)]}
    result={}
    for label in ["base","5","17"]:
        if label!="base":
            a=torch.load(OUT/f"diagnostic-{label}.pt",weights_only=True)
            for key,p in m.named_parameters():
                if p.requires_grad:p.copy_(a[key])
        result[label]={k:ablate(m,ids,rows) for k,rows in domains.items()}
    write_json(OUT/"diagnostic-ablation.json",result)
if __name__=="__main__":
    with torch.inference_mode():main()
