import collections
import json
import pathlib
import re

root=pathlib.Path(__file__).resolve().parent/"stages"/"stage2"
m=json.loads((root/"weight-only-sft-metrics.json").read_text())
rows=json.loads((root/"capabilities.json").read_text())
assert len(rows)==24
lines=["# Stage 2 weight-only SFT pilot","",f"Qwen3-0.6B received one pass over {m['examples']} demonstrations from {m['groups']} byte-replayed training papers. The only trainable parameters were Q/V rank-8 adapters. Static weights were exposed through shared INT8 blocks and exact parameter reads. Every dynamic tensor was read at the source precision. Final logits and future operations were unavailable to the interpreter. Ground-truth effect targets came from separate exact execution.","","| Capability | Base Qwen3 | After SFT |","|---|---:|---:|"]
for k,name in [("selection","Evidence selection, four candidate writes"),("retrieval","Exact retrieval, requested range"),("dependency","Correct initial dependency query"),("dependency_followed","Followed dependency to activation operand"),("intervention","Intervention effect bin and continuation change")]:
    counts=[]
    for mode in ["base","sft"]:
        a=[r[k] for r in rows if r["phase"]==mode and k in r]
        counts.append(f"{sum(a)}/{len(a)}")
    lines.append(f"| {name} | {' | '.join(counts)} |")
majority=collections.Counter(r["intervention_target"] for r in rows if r["phase"]=="base").most_common(1)[0][1]
lines+=["",f"The intervention majority baseline was {majority}/12 on these cases. The four-choice selection chance rate is 25%. Selection was evaluated with candidate operands supplied and the strongest effect hidden. Retrieval and dependency tracing required model-generated tool calls. Intervention scores used evaluator-supplied exact operand reads and constrained answer choices. The four tests are separate, and none measures open-ended search across the full graph.","","## Development loss","","| Task | Before | After |","|---|---:|---:|"]
for k in ["projection","edit"]:
    a=m["development_teacher_forced_cross_entropy_before"][k]
    b=m["development_teacher_forced_cross_entropy_after"][k]
    lines.append(f"| {k} | {a:.3f} | {b:.3f} |")
lines+=["","The capability papers were excluded from training and the teacher-forced loss check. They come from the earlier Stage 1 development families. This is a small pilot. It does not establish transferable causal reasoning. Stage 3 has not started."]
(root/"WEIGHT_ONLY_SFT.md").write_text("\n".join(lines)+"\n")
