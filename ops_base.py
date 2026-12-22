"""Untrained Qwen3 text-format comparison on the same held-out paper operands."""
import json
import torch
from offline_papers import write_json
from ops_train import OUT,evaluate,encode,load,setup

if __name__=="__main__":
    torch.set_num_threads(4)
    with torch.inference_mode():
        rev,tok,m,enc=setup("small")
        trained=json.loads((OUT/"text"/"results.json").read_text())
        assert rev==trained["revision"]
        ids=[tok.encode(a,add_special_tokens=False)[0] for a in "ABCD"]
        records=encode(tok,load("test"),trained["bins"])
        result=evaluate(m,enc,tok,ids,records,"text",["exact","shuffle"])
        write_json(OUT/"base-text.json",result)
