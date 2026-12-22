# Revised Stage 1

This architecture supersedes the exploratory dynamic codecs and layer summaries. Historical results remain available for comparison.

Each pinned model has one reusable blockwise INT8 weight archive with 64 signed INT8 values and one FP32 scale per block. Both original FP32 checkpoints remain available. Embedding matrix parameters belong to the static checkpoint. The embedding lookup outputs, all other dynamic tensors, and runtime buffers retain the exact dtype and bytes emitted by execution. The target itself runs with its original FP32 weights. Quantization changes the interpreter's optional weight view.

Qwen receives a static weight directory, compressed weight blocks on request, and exact values or dependency coordinates through budgeted tools. There is no dynamic overview. An address can identify an exact parameter or an exact recorded dynamic tensor. The pre-generation view enforces the cutoff before the output head.

## Measurements on the 8 GB M1

| Check | Measured result |
|---|---|
| Static archive | 136.3 MiB compressed alongside the 513.2 MiB original SmolLM2 archive |
| Byte-exact replay | 8/8 development papers |
| Byte-exact value reads | 48/48 embedding, attention score, attention probability, nonlinearity, residual and logit slices |
| Projection reconstruction | 280 coordinates across 7 projection types and 5 layers. Mean absolute error 0.00000069 with original weights and 0.0108 with INT8 weights. Every dynamic operand was exact. |
| Executed intervention comparison | 40 channel-write suppressions with exact activations and exact or INT8 weight columns. Four-token continuations agreed in 40/40 comparisons. The exact intervention changed 13 continuations. Mean next-logit effect deviation was 0.0121. |
| Qwen3 interface | 499 context tokens for the layer directory, dependencies, one compressed read and two exact reads. Host-directed forward pass peaked at 4.54 GiB RSS. |
| Revised SFT input smoke test | Projection and intervention examples ran with finite supervised loss at 328 and 362 context tokens. No optimizer update. |

These checks validate the architecture and host-directed evidence path. They do not show that Qwen can independently find causal operands. The transfer archive was built from the pinned checkpoint. Transfer behavior was not tested. The earlier SFT run was stopped, and its adapters will not initialize the revised run. Stage 2 now expects the weight-only architecture and saves to a separate checkpoint path.
