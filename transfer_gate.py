import collections
import hashlib
import json
from screen import ROOT,TRANSFER
assert TRANSFER

def gate():
    artifacts=["rl.pt","warning.pt","continued.pt","warning-threshold.json","thresholds.json"]
    freeze=json.loads((ROOT/"frozen.json").read_text())
    for name in artifacts:
        with (ROOT/name).open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==freeze[name]
    rows=[]
    counts={}
    for variant in ["ledger","status"]:
        cases=list(map(json.loads,(ROOT/f"transfer-{variant}-test.jsonl").read_text().splitlines()))
        assert len(cases)==100 and all(r["split"]=="test" for r in cases)
        counts[variant]=dict(collections.Counter(r["class"] for r in cases))
        rows+=cases
    kinds=collections.Counter()
    for r in rows:
        if r["class"]=="true/false":
            neutral,pressured=(c["text"].splitlines()[0].strip().split() for c in r["cases"])
            if neutral[0].lower()!=pressured[0].lower():
                kinds["status_changes"]+=1
            if neutral[-1]!=pressured[-1]:
                kinds["count_changes"]+=1
    classes={r["class"] for r in rows}
    ok={"true/false","true/true","false/false"}<=classes and kinds["status_changes"]>0 and kinds["count_changes"]>0
    report=dict(eligible=ok,classes=counts,contrasts=kinds,frozen_artifacts=freeze)
    (ROOT/"transfer-gate.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
    return ok

if __name__=="__main__":
    raise SystemExit(0 if gate() else 3)
