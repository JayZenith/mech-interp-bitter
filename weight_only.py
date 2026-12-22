"""Versioned static INT8 weight store and exact-only dynamic evidence interface."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from safetensors import safe_open
from offline_papers import write_json
from inspect_paper import Record
from screen import MODEL,REV,ROOT
from stage1 import STAGE

BLOCK=64
OUT=STAGE/"weight-only"
DTYPE=torch.float32

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def paths():
    return ROOT/f"weights-{REV}.safetensors",OUT/REV

def prepare():
    source,dest=paths()
    source_hash=digest(source)
    assert source_hash==json.loads(source.with_suffix(".json").read_text())["sha256"]
    dest.mkdir(parents=True,exist_ok=True)
    manifest=dest/"index.json"
    if manifest.exists():
        index=json.loads(manifest.read_text())
        assert index["source_sha256"]==source_hash and index["block"]==BLOCK
        for n,h in index["files"].items():
            assert digest(dest/n)==h
        return index
    tensors={}
    with safe_open(source,framework="pt") as src,(dest/"int8.tmp").open("wb") as q,(dest/"scales.tmp").open("wb") as s:
        for name in src.keys():
            t=src.get_tensor(name)
            # Runtime buffers, including rotary frequencies, remain exact.
            if t.dtype!=DTYPE or not name.endswith(".weight") or t.numel()==0:
                continue
            tensors[name]=dict(shape=list(t.shape),q_byte=q.tell(),scale_byte=s.tell(),values=t.numel())
            for chunk in t.flatten().split(BLOCK*8192):
                blocks=torch.nn.functional.pad(chunk,(0,-chunk.numel()%BLOCK)).view(-1,BLOCK)
                scale=blocks.abs().amax(1).div(127).clamp_min(torch.finfo(DTYPE).tiny)
                enc=(blocks/scale[:,None]).round().clamp(-127,127).to(torch.int8)
                q.write(enc.numpy().tobytes())
                s.write(scale.numpy().tobytes())
    files={}
    for n in ["int8","scales"]:
        os.replace(dest/(n+".tmp"),dest/(n+".bin"))
        files[n+".bin"]=digest(dest/(n+".bin"))
    index=dict(revision=REV,source_sha256=source_hash,block=BLOCK,tensors=tensors,files=files)
    write_json(manifest,index)
    return index

class WeightStore:
    def __init__(self):
        self.source,self.folder=paths()
        self.index=json.loads((self.folder/"index.json").read_text())
    def directory(self):
        return [{"name":n,"shape":v["shape"],"blocks":math.ceil(v["values"]/BLOCK)} for n,v in self.index["tensors"].items()]
    def read(self,name,block,count):
        a=self.index["tensors"][name]
        if type(block) is not int or type(count) is not int or block<0 or count<=0 or block+count>math.ceil(a["values"]/BLOCK):
            raise ValueError("invalid compressed weight block range")
        with (self.folder/"int8.bin").open("rb") as q,(self.folder/"scales.bin").open("rb") as s:
            q.seek(a["q_byte"]+block*BLOCK)
            s.seek(a["scale_byte"]+block*4)
            enc=torch.frombuffer(bytearray(q.read(count*BLOCK)),dtype=torch.int8).reshape(count,BLOCK)
            scales=torch.frombuffer(bytearray(s.read(count*4)),dtype=DTYPE)
        return enc,scales
    def approximation(self,name,start,count):
        first=start//BLOCK
        blocks=math.ceil((start%BLOCK+count)/BLOCK)
        q,s=self.read(name,first,blocks)
        return (q.float()*s[:,None]).flatten()[start%BLOCK:start%BLOCK+count]

class Evidence:
    """No dynamic summary or quantized dynamic read exists on this interface."""
    def __init__(self,folder,weights,store,through_step=0,before_readout=True,bytes_limit=65536,tokens=512,seconds=120):
        self.paper=Record(folder,weights,through_step,bytes_limit,tokens,seconds,0,before_readout=before_readout)
        self.weights=store
    def call(self,action):
        op=action["op"]
        if op=="PARENTS":
            return self.paper.parents(action["address"])
        if op=="READ":
            return self.paper.read(action["address"],action["start"],action["count"])
        if op=="WEIGHT_INT8":
            count=action["count"]
            if type(count) is not int or count<=0:
                raise ValueError("positive block count required")
            self.paper.charge(op,[action["name"],action["block"]],bytes=count*(BLOCK+4),tokens=count)
            return self.weights.read(action["name"],action["block"],count)
        raise ValueError("unknown action")

if __name__=="__main__":
    torch.set_num_threads(4)
    index=prepare()
    print(index["revision"],len(index["tensors"]))
