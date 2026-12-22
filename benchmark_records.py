"""Serial ten-record capture, diagnostic backward, replay and eviction verification."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from screen import ROOT

def swap():
    s=subprocess.check_output(["sysctl","-n","vm.swapusage"],text=True)
    return float(re.search(r"used\s*=\s*([\d.]+)M",s)[1])

def measure(script,*args):
    start=time.monotonic()
    baseline=peak=swap()
    with tempfile.TemporaryFile(mode="w+") as log:
        proc=subprocess.Popen(["/usr/bin/time","-l",sys.executable,script,*map(str,args)],stderr=log)
        while proc.poll() is None:
            peak=max(peak,swap())
            time.sleep(.4)
        log.seek(0)
        out=log.read()
        if proc.returncode:
            raise RuntimeError(out)
    return dict(seconds=time.monotonic()-start,rss_bytes=int(re.search(r"(\d+)\s+maximum resident set size",out)[1]),swap_start_MiB=baseline,swap_end_MiB=swap(),swap_sampled_peak_MiB=peak)

if __name__=="__main__":
    result=ROOT/"profile.jsonl"
    completed={r["index"] for r in map(json.loads,result.read_text().splitlines())} if result.exists() else set()
    for i in range(10):
        if i in completed:
            continue
        row={"index":i}
        for stage in ["first","regenerated"]:
            with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
                folder=Path(tmp)/"paper"
                row[stage]=measure("paper.py","capture",folder,"--records","ledger-dev.jsonl","--index",i)
                meta=json.loads((folder/"meta.json").read_text())
                if stage=="first":
                    row["bytes"]=sum(f.stat().st_size for f in folder.iterdir())
                    row["hashes"]=meta
                    row["backward"]=measure("backward.py",folder)
                    row["replay"]=measure("paper.py","replay",folder)
                else:
                    assert meta==row["hashes"]
        with result.open("a") as f:
            f.write(json.dumps(row)+"\n")
