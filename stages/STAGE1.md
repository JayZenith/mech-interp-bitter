# Stage 1 pilot

Four SmolLM2-135M-Instruct development papers passed bitwise disk replay at the recorded ATen boundary. Each eight-token paper occupies 376.4 MiB. The 513 MiB FP32 checkpoint is shared and matched the loaded model tensors exactly. Raw records and pinned checkpoint remain on the Mac. The four-paper initial run took 16.88 seconds and peaked at 1.01 GiB RSS. These measurements exclude Qwen.

## Reconstruction and replay

| Representation | Mean absolute dot-product error, 12 coordinates | Mean absolute error of the largest logit-effect component, 16 edits |
|---|---:|---:|
| Exact operands | 0.00000021 | Reference |
| Blockwise INT8 plus FP32 scales | 0.01162 | 0.00054 |
| One mean per 64-value block | 0.46496 | 2.87510 |

The intervention error is the mean across edits of the infinity norm of the difference between exact and approximate changes to the next-token logit vector. These are operand fidelity tests. They execute the frozen target with the reconstructed edit value and do not measure Qwen's ability to predict an edit unaided.

The exact patches changed the generated four-token sequence on 7 of 16 edits. INT8 agreed with the exact sequence on all 16, while block means disagreed on 7. The edits suppress high-magnitude MLP channels in two selected layers. Near-zero values, small effects, attention interventions, other targets, and a broader sample remain untested.

Each Q-projection probe followed recorded parent links, fetched its 576-value operands and reconstructed the selected output with exact reads. Raw FP32 operands used 4,608 bytes per probe. INT8 blocks and scales used 1,224 bytes, excluding framing and addresses. Block means used 72 bytes. INT8 alone reduces bytes per operand. It does not solve the context problem for a whole paper.

## Gate

The coarse overview is an index and prioritization aid. Its summaries do not expose enough information to reconstruct arbitrary operands. Exact reads and dependency links are required for claims about specific computations. The numerical tests validate the host capture and retrieval path and the selected codecs. They do not validate learned evidence selection, mechanistic reasoning, or unaided intervention prediction. The recorder exposes ATen operations on this eager inference path. Kernel internals and Python cache mutations are not independently traced as graph nodes.

Training and final transfer evaluation have not begun.

## Qwen3 integration

Pinned Qwen3-0.6B ran on the 8 GB M1 at its native width of 1,024. One nine-row overview plus dependency metadata and a host-directed exact 576-value read occupied 399 context tokens. The untrained model emitted a PARENTS call for the requested coordinate. The bridge accepted its singleton-wrapped address. This was one successful call, not a measure of tool-use reliability.

The 64-token cached smoke test reached 2.81 GiB process RSS and 3.75 GiB OS peak process footprint. The first run coincided with roughly 808 MiB of system swap growth. A subsequent run did not grow swap. These are inference measurements. Qwen3 backward memory remains unmeasured.
