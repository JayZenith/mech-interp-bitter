"""Addressed reads over a public prefix of a saved computation."""
import json
import math
import time
from pathlib import Path
import torch

class BudgetExceeded(Exception):
    pass

class Record:
    def __init__(self,folder,weights,through_step,byte_limit,token_limit,seconds,replay_limit,before_readout=False):
        self.folder=Path(folder)
        self.weights=weights
        self.nodes=[]
        with (self.folder/"ops.jsonl").open() as f:
            for line in f:
                node=json.loads(line)
                if node["step"]>through_step or (before_readout and node["scope"]=="lm_head"):
                    break
                self.nodes.append(node)
        self.limit={"bytes":byte_limit,"tokens":token_limit,"replay":replay_limit}
        self.used=dict.fromkeys(self.limit,0)
        self.started=time.monotonic()
        self.seconds=seconds
        self.log=[]
        self.hidden=set()

    def charge(self,action,address,**cost):
        exhausted=time.monotonic()-self.started>self.seconds or any(self.used[k]+v>self.limit[k] for k,v in cost.items())
        self.log.append(dict(action=action,address=address,cost=cost,exhausted=exhausted))
        if exhausted:
            raise BudgetExceeded(action)
        for k,v in cost.items():
            self.used[k]+=v

    def describe(self,address):
        node,field,*path=address
        if not 0<=node<len(self.nodes) or node in self.hidden or field not in ["outputs","args","kwargs"]:
            raise ValueError("unavailable coordinate")
        desc=self.nodes[node][field]
        for key in path:
            if isinstance(key,int) and key<0:
                raise ValueError("invalid index")
            desc=desc[key]
        return desc

    def parents(self,address):
        self.describe(address)
        node=address[0]
        links=[]
        def follow(x,path):
            if isinstance(x,dict) and "parent" in x:
                n,i=x["parent"]
                if n not in self.hidden:
                    links.append([n,"outputs",i])
            elif isinstance(x,dict) and ("weight" in x or "pos" in x):
                links.append([node,*path])
            elif isinstance(x,(dict,list)):
                for k,v in (x.items() if isinstance(x,dict) else enumerate(x)):
                    follow(v,[*path,k])
        for field in ["args","kwargs"]:
            follow(self.nodes[node][field],[field])
        self.charge("PARENTS",address,tokens=len(links))
        return links

    def read(self,address,start,count):
        desc=self.describe(address)
        if "parent" in desc:
            n,i=desc["parent"]
            desc=self.describe([n,"outputs",i])
        dtype=getattr(torch,desc["dtype"])
        size=torch.empty((),dtype=dtype).element_size()
        length=math.prod(desc["shape"])
        if count<=0 or start<0 or start+count>length:
            raise ValueError("invalid slice")
        blocks=math.ceil(count/64)
        self.charge("READ",address,bytes=count*size,tokens=blocks)
        if "pos" in desc:
            with (self.folder/"values.bin").open("rb") as f:
                f.seek(desc["pos"]+start*size)
                values=torch.frombuffer(bytearray(f.read(count*size)),dtype=dtype).clone()
        else:
            weight=self.weights[desc["weight"]].as_strided(desc["shape"],desc["stride"],desc["offset"])
            flat=torch.arange(start,start+count)
            values=weight[torch.unravel_index(flat,weight.shape)] if weight.ndim else weight.reshape(1)
        return [(start+i,values[i:i+64]) for i in range(0,count,64)]

def embed_read(node,field_id,slot,start,values):
    """Reserved exact FP32 slots, element presence mask, and split integer address."""
    out=torch.zeros(896)
    n=len(values)
    v=values.detach().reshape(-1)
    numeric=v.to(torch.float32)
    out[:n]=torch.nan_to_num(numeric,nan=0.0,posinf=0.0,neginf=0.0)
    if not torch.isfinite(numeric).all() or not torch.equal(numeric.to(v.dtype),v):
        # Preserve source bits in exactly representable byte lanes when a single FP32 lane cannot.
        bytes_=v.contiguous().view(torch.uint8).reshape(n,-1)
        out[160:160+bytes_.numel()]=bytes_.float().flatten()
        out[159]=v.element_size()
    out[64:64+n]=1
    for i,x in enumerate([node,field_id,slot,start]):
        out[128+2*i]=x>>16
        out[129+2*i]=x&65535
    return out
