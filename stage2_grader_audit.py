"""Positive/negative controls for exact-read and dependency scoring."""
import json
from pathlib import Path
from inspect_paper import Record
from offline_papers import write_json
from paper import raw
from stage1 import DATA,STAGE

def main():
    out=STAGE/"stage2"
    cases=json.loads((DATA/"expanded"/"metrics.json").read_text())[6:]
    count=0
    for r in cases:
        folder=DATA/"expanded"/r["group"]
        rec=Record(folder,{},0,65536,1024,60,0,before_readout=True)
        for e in r["projections"]:
            address=e["dependency_path"][0]
            p=rec.parents(address)[0]
            d=rec.describe(p)
            assert p!=address and p[0]<address[0]
            start=(d["shape"][-2]-1)*d["shape"][-1]
            a=rec.read(p,start,64)
            with (folder/"values.bin").open("rb") as f:
                size=a[0][1].element_size()
                f.seek(d["pos"]+size*start)
                assert raw(a[0][1])==f.read(size*64)
            assert raw(a[0][1])!=raw(rec.read(p,start+1,64)[0][1])
            count+=1
    prior=json.loads((out/"capabilities.json").read_text())
    formatting={}
    for phase in ["base","sft"]:
        rec=[a for r in prior if r["phase"]==phase for k in ["retrieval_response","dependency_response"] for a in r.get(k,[])]
        formatting[phase]=dict(responses=len(rec),parsed=sum("call" in a for a in rec),accepted=sum(bool(a.get("accepted")) for a in rec),rejected=sum("error" in a for a in rec))
    write_json(out/"grader-audit.json",dict(exact_controls=count,offset_negative_controls=count,formatting=formatting))
if __name__=="__main__":main()
