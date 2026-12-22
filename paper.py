"""CPU FP32 ATen trace with disk-backed tensor coordinates and replay."""
import argparse
import hashlib
import json
import weakref
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import AutoModelForCausalLM, DynamicCache
from screen import MODEL, REV, ROOT

def layout(t):
    return dict(dtype=str(t.dtype).split(".")[-1],shape=list(t.shape),stride=list(t.stride()),offset=t.storage_offset())

def raw(t):
    return t.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()

class Paper(TorchDispatchMode):
    def __init__(self, folder, model):
        self.folder=folder
        folder.mkdir(parents=True,exist_ok=False)
        self.graph=(folder/"ops.jsonl").open("w")
        self.values=(folder/"values.bin").open("wb")
        self.addresses={}
        self.weights={}
        self.scope=[]
        self.step=0
        self.count=0
        self.handles=[]
        for name,t in list(model.named_parameters())+list(model.named_buffers()):
            self.weights[t.untyped_storage().data_ptr()] = name
        for name,module in model.named_modules():
            self.handles.append(module.register_forward_pre_hook(lambda m,a,n=name:self.scope.append(n)))
            self.handles.append(module.register_forward_hook(lambda m,a,v:(self.scope.pop(),None)[1]))

    def store(self,t):
        addr=self.weights.get(t.untyped_storage().data_ptr()) if t.numel() else None
        if addr is not None:
            return {"weight":addr,**layout(t)}
        data=raw(t)
        pos=self.values.tell()
        self.values.write(data)
        return {"pos":pos,"size":len(data),**layout(t)}

    def pack(self,x):
        if isinstance(x,torch.Tensor):
            ref=self.addresses.get(id(x))
            if ref and ref[0]() is x:
                return {"parent":ref[1]}
            return self.store(x)
        if isinstance(x,(torch.dtype,torch.device,torch.layout,torch.memory_format)):
            return {"torch":str(x)}
        if isinstance(x,(tuple,list)):
            return [self.pack(i) for i in x]
        if isinstance(x,dict):
            return {k:self.pack(v) for k,v in x.items()}
        return x

    def __torch_dispatch__(self,op,types,args=(),kwargs=None):
        kw=kwargs or {}
        inputs=self.pack(args)
        options=self.pack(kw)
        value=op(*args,**kw)
        flat=list(value) if isinstance(value,(tuple,list)) else [value]
        outputs=[]
        for i,t in enumerate(flat):
            if isinstance(t,torch.Tensor):
                outputs.append(self.store(t))
                self.addresses[id(t)] = (weakref.ref(t),[self.count,i])
            else:
                outputs.append(t)
        self.graph.write(json.dumps(dict(id=self.count,step=self.step,scope=self.scope[-1] if self.scope else "",op=str(op),args=inputs,kwargs=options,outputs=outputs))+"\n")
        self.count+=1
        return value

    def close(self):
        for h in self.handles:
            h.remove()
        self.graph.close()
        self.values.close()

def generate(model,ids,length,paper=None):
    cache=DynamicCache()
    logits=[]
    tokens=[]
    for step in range(length):
        if paper:
            paper.step=step
        out=model(input_ids=ids,past_key_values=cache,use_cache=True)
        last=out.logits[:,-1,:]
        logits.append(last.detach().clone())
        ids=last.argmax(-1,keepdim=True)
        tokens.append(ids.item())
    return torch.cat(logits),tokens

def capture(model,case,folder):
    ids=torch.tensor([case["input_ids"]])
    baseline,tokens=generate(model,ids,len(case["output_ids"]))
    assert tokens==case["output_ids"]
    paper=Paper(folder,model)
    try:
        with paper:
            observed,selected=generate(model,ids,len(tokens),paper)
    finally:
        paper.close()
    assert torch.equal(baseline,observed) and selected==tokens
    meta=dict(model=MODEL,revision=REV,input_ids=case["input_ids"],output_ids=tokens,logits_sha256=hashlib.sha256(raw(observed)).hexdigest())
    for filename in ["ops.jsonl","values.bin"]:
        with (folder/filename).open("rb") as f:
            meta[filename]=hashlib.file_digest(f,"sha256").hexdigest()
    (folder/"meta.json").write_text(json.dumps(meta))

def replay(model,folder,exact_bytes=False):
    meta=json.loads((folder/"meta.json").read_text())
    weights=dict(list(model.named_parameters())+list(model.named_buffers()))
    with (folder/"values.bin").open("rb") as values, (folder/"ops.jsonl").open() as graph:
        coordinates={}
        def unpack(x):
            if isinstance(x,list):
                return [unpack(a) for a in x]
            if not isinstance(x,dict):
                return x
            if "parent" in x:
                return unpack(coordinates[tuple(x["parent"])])
            if "weight" in x:
                return weights[x["weight"]].as_strided(x["shape"],x["stride"],x["offset"])
            if "pos" in x:
                values.seek(x["pos"])
                data=bytearray(values.read(x["size"]))
                dtype=getattr(torch,x["dtype"])
                dense=torch.frombuffer(data,dtype=dtype).reshape(x["shape"]) if data else torch.empty(x["shape"],dtype=dtype)
                if list(dense.stride())==x["stride"] and not x["offset"]:
                    return dense
                length=x["offset"]+1+sum(max(0,n-1)*s for n,s in zip(x["shape"],x["stride"]))
                view=torch.empty(length,dtype=dtype).as_strided(x["shape"],x["stride"],x["offset"])
                index=tuple(0 if n and not s else slice(None) for n,s in zip(x["shape"],x["stride"]))
                view[index].copy_(dense[index])
                return view
            if "torch" in x:
                return torch.device("cpu") if x["torch"]=="cpu" else getattr(torch,x["torch"].split(".")[-1])
            return {k:unpack(v) for k,v in x.items()}
        for line in graph:
            node=json.loads(line)
            ns,name,overload=node["op"].split(".")
            op=getattr(getattr(getattr(torch.ops,ns),name),overload)
            outputs=op(*unpack(node["args"]),**unpack(node["kwargs"]))
            actual=outputs if isinstance(outputs,(tuple,list)) else [outputs]
            for i,(a,desc) in enumerate(zip(actual,node["outputs"],strict=True)):
                expected=unpack(desc)
                if isinstance(a,torch.Tensor):
                    equal=raw(a)==raw(expected) if exact_bytes else torch.equal(a,expected)
                    assert equal,(node["id"],node["op"])
                else:
                    assert a==expected
                coordinates[(node["id"],i)]=desc
    logits,tokens=generate(model,torch.tensor([meta["input_ids"]]),len(meta["output_ids"]))
    assert tokens==meta["output_ids"] and hashlib.sha256(raw(logits)).hexdigest()==meta["logits_sha256"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["capture","replay"])
    p.add_argument("folder",type=Path)
    p.add_argument("--index",type=int,default=0)
    p.add_argument("--records",default="dev.jsonl")
    opt=p.parse_args()
    torch.set_num_threads(4)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
    with torch.inference_mode():
        if opt.action=="capture":
            r=json.loads((ROOT/opt.records).read_text().splitlines()[opt.index//2])
            capture(model,r["cases"][opt.index%2],opt.folder)
        else:
            replay(model,opt.folder)
