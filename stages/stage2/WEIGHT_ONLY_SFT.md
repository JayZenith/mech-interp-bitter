# Stage 2 weight-only SFT pilot

Qwen3-0.6B received one pass over 234 demonstrations from 13 byte-replayed training papers. The only trainable parameters were Q/V rank-8 adapters. Static weights were exposed through shared INT8 blocks and exact parameter reads. Every dynamic tensor was read at the source precision. Final logits and future operations were unavailable to the interpreter. Ground-truth effect targets came from separate exact execution.

| Capability | Base Qwen3 | After SFT |
|---|---:|---:|
| Evidence selection, four candidate writes | 3/12 | 4/12 |
| Exact retrieval, requested range | 0/6 | 0/6 |
| Correct initial dependency query | 0/6 | 0/6 |
| Followed dependency to activation operand | 0/6 | 0/6 |
| Intervention effect bin and continuation change | 0/12 | 0/12 |

The intervention majority baseline was 5/12 on these cases. The four-choice selection chance rate is 25%. Selection was evaluated with candidate operands supplied and the strongest effect hidden. Retrieval and dependency tracing required model-generated tool calls. Intervention scores used evaluator-supplied exact operand reads and constrained answer choices. The four tests are separate, and none measures open-ended search across the full graph.

## Development loss

| Task | Before | After |
|---|---:|---:|
| projection | 2.586 | 0.756 |
| edit | 2.291 | 0.472 |

The capability papers were excluded from training and the teacher-forced loss check. They come from the earlier Stage 1 development families. This is a small pilot. It does not establish transferable causal reasoning. Stage 3 has not started.
