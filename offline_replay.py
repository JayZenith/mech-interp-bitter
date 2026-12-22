"""Regenerate any evicted paper to a new directory and replay all saved operations."""
import argparse
import json
import os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from offline_papers import OUT
from paper import capture,replay
from screen import MODEL, REV

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("paper_id")
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    meta=json.loads((OUT/args.paper_id/"meta.json").read_text())
    if meta["revision"]!=REV:
        if os.environ.get("INTERPRETER_TARGET")=="heldout":
            raise ValueError("checkpoint revision mismatch")
        os.environ["INTERPRETER_TARGET"]="heldout"
        import sys
        os.execv(sys.executable,[sys.executable,*sys.argv])
    torch.set_num_threads(4)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval().requires_grad_(False)
    with torch.inference_mode():
        capture(model,meta,args.directory)
        assert json.loads((args.directory/"meta.json").read_text())==meta
        replay(model,args.directory)
    print("Verified exact hashes and replay",args.paper_id)
