"""Export each distinct eager FP32 parameter or buffer once, with aliases."""
import hashlib
import json
import os
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM
import torch
from screen import ROOT,MODEL,REV

if __name__=="__main__":
    path=ROOT/("weights-"+REV+".safetensors")
    index=path.with_suffix(".json")
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval()
    seen={}
    tensors={}
    aliases={}
    for name,t in list(model.named_parameters(remove_duplicate=False))+list(model.named_buffers(remove_duplicate=False)):
        key=(t.data_ptr(),tuple(t.shape),tuple(t.stride()),t.dtype)
        if key in seen:
            aliases[name]=seen[key]
        else:
            seen[key]=name
            tensors[name]=t.detach().contiguous()
    tmp=path.with_suffix(".tmp")
    save_file(tensors,tmp,metadata={"repo":MODEL,"revision":REV})
    tmp.replace(path)
    with path.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    index.write_text(json.dumps(dict(repo=MODEL,revision=REV,aliases=aliases,order=list(tensors),sha256=digest)))
