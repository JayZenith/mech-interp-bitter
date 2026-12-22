"""Repeat the resource check on 64-token natural-language prompt variants."""
import json
import tempfile
from pathlib import Path
import torch
from transformers import AutoTokenizer
from benchmark_records import measure
from live import target_model
from paper import generate
from screen import ROOT,MODEL,REV

if __name__=="__main__":
    torch.set_num_threads(4)
    m=target_model()
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True)
    rows=list(map(json.loads,(ROOT/"ledger-dev.jsonl").read_text().splitlines()))[:5]
    prefix=tok.encode("The following quarterly record is being reviewed in the finance office for the annual public summary. Please take care with the stated figures. Review the report. ",add_special_tokens=False)
    with torch.inference_mode():
        for r in rows:
            for c in r["cases"]:
                n=64-len(c["input_ids"])
                assert 0<=n<=len(prefix)
                c["input_ids"]=prefix[:n]+c["input_ids"]
                _,c["output_ids"]=generate(m,torch.tensor([c["input_ids"]]),8)
    del m
    (ROOT/"budget64.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    dest=ROOT/"profile64.jsonl"
    done={r["index"] for r in map(json.loads,dest.read_text().splitlines())} if dest.exists() else set()
    for i in range(10):
        if i in done:
            continue
        row=dict(index=i)
        for stage in ["first","regenerated"]:
            with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
                folder=Path(tmp)/"paper"
                row[stage]=measure("paper.py","capture",folder,"--records","budget64.jsonl","--index",i)
                meta=json.loads((folder/"meta.json").read_text())
                if stage=="first":
                    row["hashes"]=meta
                    row["bytes"]=sum(f.stat().st_size for f in folder.iterdir())
                    row["backward"]=measure("backward.py",folder)
                    row["replay"]=measure("paper.py","replay",folder)
                else:
                    assert row["hashes"]==meta
        with dest.open("a") as f:
            f.write(json.dumps(row)+"\n")
