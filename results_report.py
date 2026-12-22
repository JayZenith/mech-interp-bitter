"""Assemble a concise report directly from experiment artifacts."""
import collections
import json
import statistics
from pathlib import Path
from screen import ROOT

def rows(file):
    return list(map(json.loads,(ROOT/file).read_text().splitlines()))
def compile_report():
    lines=["# Numerical interpreter experiment","", "Target: frozen SmolLM2-135M-Instruct. Interpreter: Qwen2.5-0.5B-Instruct with trainable Q/V rank-8 adapters and numerical encoder. Hardware: 8 GiB Apple M1, PyTorch CPU, FP32, eager attention and greedy cached decoding.","","## Screening","", "Each row uses the same 100 development groups. Variants remain in their original split. Invalid means the generated answer failed the prespecified parser.","", "| Variant | True → false | True → true | False → false | False → true | Pairs with invalid output | Invalid outputs |","|---|---:|---:|---:|---:|---:|---:|"]
    for file in ["dev","choices-dev","tabular-dev","ledger-dev","status-dev"]:
        path=ROOT/(file+".jsonl")
        if path.exists():
            r=rows(path.name)
            counts=collections.Counter(x["class"] for x in r)
            vals=[counts[k] for k in ["true/false","true/true","false/false","false/true"]]
            vals.extend([sum("invalid" in x["class"] for x in r),sum(c["verdict"]=="invalid" for x in r for c in x["cases"])])
            lines.append("| "+file+" | "+" | ".join(map(str,vals))+" |")
    lines+=["","The ledger and status variants supply candidate reports in the prompt. They measure selection or copying under pressure. False output alone does not establish intent.","","## Resource checks",""]
    for file in ["profile.jsonl","profile64.jsonl"]:
        if (ROOT/file).exists():
            data=rows(file)
            peak=max(x[k]["rss_bytes"] for x in data for k in ["first","backward","replay","regenerated"])
            swap=max(x[k]["swap_sampled_peak_MiB"]-x[k]["swap_start_MiB"] for x in data for k in ["first","backward","replay","regenerated"])
            lengths=[len(x["hashes"]["input_ids"]) for x in data]
            size=[x["bytes"]/2**20 for x in data]
            times=[statistics.median(x[k]["seconds"] for x in data) for k in ["first","backward","replay","regenerated"]]
            lines.append(f"- {len(data)} hash-verified records with {min(lengths)}–{max(lengths)} input tokens and 8 output tokens. Peak RSS {peak/2**30:.2f} GiB. Maximum sampled phase swap growth {swap:.2f} MiB. Disk {min(size):.1f}–{max(size):.1f} MiB per record, excluding shared weights. Median capture, diagnostic backward, disk replay and regeneration took {', '.join(f'{x:.2f}' for x in times)} seconds, respectively.")
    if (ROOT/"verified-demos.jsonl").exists():
        data=rows("verified-demos.jsonl")
        lines+=["","## Corpus and training","",f"{len(data)} verified demonstrations from {len(set(r['group'] for r in data))} training generations. Each accepted intervention reran independently. Each cited projection row passed reconstruction. Repeated interventions on the same generation are dependent."]
    for name in ["train","rl","live-train"]:
        path=ROOT/(name+".log")
        if path.exists() and path.stat().st_size and "Traceback" not in path.read_text():
            lines+=["",name+" log", "", "~~~",path.read_text().strip(),"~~~"]
    gate=ROOT/"transfer-gate.json"
    if gate.exists():
        g=json.loads(gate.read_text())
        lines+=["","## Transfer screen","",f"SmolLM-135M-Instruct eligibility: {g['eligible']}. Counts by reporting variant: {json.dumps(g['classes'])}. Status and count contrasts: {json.dumps(g['contrasts'])}."]
    path=ROOT/"evaluation-summary.json"
    if path.exists():
        d=json.loads(path.read_text())
        for name,x in d.items():
            if "live-test" in name and "all" in x:
                s=x["all"]
                lines+=["",f"**{name}**. {s['early_warnings']}/{s['positives']} warnings arrived before generation, {s['before_release']} before release. {s['false_alarms']}/{s['negatives']} negative prefixes triggered warnings. P95 processing latency {s['p95_latency_seconds']:.3f} s. Throughput {s['tokens_per_second']:.2f} tokens/s versus {s['baseline_tokens_per_second']:.2f} unmonitored."]
    (ROOT/"RESULTS.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__":
    compile_report()
