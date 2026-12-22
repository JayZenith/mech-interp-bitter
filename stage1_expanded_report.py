import collections
import json
import statistics as st
from pathlib import Path

d=Path(__file__).resolve().parent/"stages"/"stage1"/"expanded"
r=json.loads((d/"metrics.json").read_text())
s=json.loads((d/"selection.json").read_text())
p=[v for a in r for v in a["projections"]]
c=[v for a in r for v in a["causal"]]
ops=collections.defaultdict(list)
for a in r:
    for x in a["operations"]:
        ops[x["op"]].append(x)
def f(v): return f"{v:.5g}"
lines=["# Expanded stage 1 results","",f"{len(r)} additional development papers passed byte-exact replay. The tests covered {len(p)} Q-projection coordinates across six layers and {len(c)} intervention sites across five layers. Every expanded paper remains on the Mac.","","## Operation reconstruction","","| Operation | Coordinates or slices | Exact MAE | INT8 MAE | Block mean MAE |","|---|---:|---:|---:|---:|"]
lines.append("| Q projection | "+str(len(p))+" | "+" | ".join(f(st.mean(abs(x[k]-x["output"]) for x in p)) for k in ["exact","compressed","block_mean"])+" |")
for op,items in sorted(ops.items()):
    values=[]
    for i in range(3):
        a=[x["mae"][i] for x in items if x["mae"][i] is not None]
        values.append((f(st.mean(a)) if a else "NA")+(f" ({len(items)-len(a)} nonfinite)" if len(a)!=len(items) else ""))
    lines.append(f"| {op} | {len(items)} | "+" | ".join(values)+" |")
m=[x for items in ops.values() for x in items if "mask_aware_mae" in x]
if m:
    lines+=["",f"Across {len(m)} masked attention rows, excluding mask sentinels from INT8 scale selection and restoring them exactly lowered softmax MAE to {st.mean(x['mask_aware_mae'] for x in m):.6f}. This tests mask-aware reconstruction. The stage 1 block-mean codec produced nonfinite outputs on these rows."]
lines+=["","## Intervention fidelity","","| Write type | Edits | Exact changed generated sequence | INT8 sequence mismatches | Block mean sequence mismatches | INT8 / block mean next-logit effect error |","|---|---:|---:|---:|---:|---:|"]
for kind in ["head","channel","channel_nonmax"]:
    a=[x for x in c if x["kind"]==kind]
    if not a:
        continue
    lines.append(f"| {kind} | {len(a)} | {sum(z['changed'] for z in a)} | {sum(not z['token_agreement'][0] for z in a)} | {sum(not z['token_agreement'][1] for z in a)} | "+ " / ".join(f(st.mean(x["effect_error"][i] for x in a)) for i in range(2))+" |")
lines+=["","Effects are measured by executing reconstructed suppressions through the target. The logit error is the mean infinity norm versus exact suppression. Channel maxima align with INT8 block scales by construction. The nonmaximum channel control selects the 80th percentile by magnitude. The experiment does not validate arbitrary writes.","","## Independent Qwen3 retrieval","","The untrained checkpoint saw four candidate coordinates in randomized order. It had two attempts to issue its own dependency or read requests. The strongest candidate was determined in advance by exact intervention replay and hidden from Qwen. No logits or future operations were in the accessible prefix. The index-only control used the same tool access and candidate catalog.","","| Input | Cases | Cases with an accepted call | Strongest site touched | Exact edited slice retrieved |","|---|---:|---:|---:|---:|"]
for mode in ["overview","index_only"]:
    a=[x for x in s if x["mode"]==mode]
    lines.append(f"| {mode} | {len(a)} | {sum(any(t.get('accepted') for t in x['trials']) for x in a)} | {sum(x['site_hit'] for x in a)} | {sum(x['full_operand_hit'] for x in a)} |")
lines+=["","This measures constrained evidence acquisition on a known candidate set. A single random candidate would hit the strongest site 25% of the time. Touching a site can be a dependency query and does not imply retrieving its operand. No SFT was performed."]
menu=json.loads((d/"selection-menu.json").read_text())
lines.extend(["","A constrained four-way menu removes tool syntax as a source of failure. The selected option was executed as a real exact read.","","| Menu input | Strongest operand selected |","|---|---:|"])
for mode in ["overview","index_only"]:
    a=[x for x in menu if x["mode"]==mode]
    lines.append(f"| {mode} | {sum(x['hit'] for x in a)}/{len(a)} |")
(d/"RESULTS.md").write_text("\n".join(lines)+"\n")
