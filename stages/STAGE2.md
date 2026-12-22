# Stage 2 first mechanistic SFT pass

The pinned Qwen3-0.6B starts from its original weights with new Q/V LoRA adapters. The host supplies exact FP32 operands and exact byte lanes as numerical embeddings. The paper records cover the frozen eager SmolLM2-135M-Instruct execution. No target model weights are trained.

Each training paper is replayed byte-for-byte. A second independent execution reproduces the demonstration targets. The first task retrieves a projection's activation and weight row through its recorded parents and reconstructs the selected output. The second retrieves the edited operand and predicts the largest absolute next-logit change in three bins and whether the four-token continuation changes. The effect labels are computed from an actual suppression and downstream execution. They enter only the supervised completion. Tool returns and task text are masked from the loss.

The pilot covers assigned sites. It neither trains site discovery across the whole paper nor uses generated answers as model input. It uses the historical training scenario families. The expanded Stage 1 papers are development only. Fresh final tests and held-out transfer are reserved. New pressure levels, identical-prompt verified mechanism variants and broader mechanism coverage remain to be collected after the pilot.

Evaluation separates teacher-forced loss from free-running dependency calls, operand coverage and numerical outcome prediction. A lower teacher-forced loss cannot establish autonomous tool use.
