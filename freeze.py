import hashlib
import json
from screen import ROOT
names=["encoder-probe.pt","rl.pt","warning.pt","continued.pt","warning-threshold.json","thresholds.json","split.json","transfer.json"]
out={}
for name in names:
    with (ROOT/name).open("rb") as f:
        out[name]=hashlib.file_digest(f,"sha256").hexdigest()
path=ROOT/"frozen.json"
if path.exists():
    assert out==json.loads(path.read_text())
else:
    path.write_text(json.dumps(out,indent=2))
