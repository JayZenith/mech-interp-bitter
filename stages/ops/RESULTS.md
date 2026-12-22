# Isolated numerical operations

The frozen SmolLM2 papers supply all operands and labels. The matrix multiplication task predicts a four-coordinate contribution to a projection dot product. The attention task predicts a four-key contribution to the weighted value sum using recorded normalized probabilities. The MLP task predicts one gated channel, SiLU(gate) × up. The dot-product and attention contributions plus their omitted terms reconstruct the original output. This experiment does not cover full-size matrix multiplication or learning the attention softmax.

Numerical packets preserve FP32 operand bytes. Packed puts each input vector into a separate token; paired puts aligned operands into one token per coordinate. Bilinear adds the aligned product as a third numerical feature, then trains the numerical encoder and Qwen LoRA together. Text renders floats to nine significant digits. All Qwen runs use the same 0.6B checkpoint, examples, labels, and one-epoch optimizer schedule. Four ordered output bins use training-only quartiles. The shuffled control replaces operands with another pair from a different paper of the same operation.

| Split | Papers | Examples |
|---|---:|---:|
| train | 36 | 432 |
| dev | 8 | 96 |
| test | 18 | 216 |

Maximum absolute error when replaying the original recorded operation: 4.3e-06.

| Format | Operation | Exact | Masked | Shuffled | Exact − shuffled, 95% paired interval |
|---|---|---:|---:|---:|---:|
| packed | matmul | 23/72 | 23/72 | 23/72 | +0.0 to +0.0 pp |
| packed | attention | 19/72 | 12/72 | 19/72 | +0.0 to +0.0 pp |
| packed | mlp | 15/72 | 15/72 | 15/72 | +0.0 to +0.0 pp |
| paired | matmul | 14/72 | 14/72 | 14/72 | +0.0 to +0.0 pp |
| paired | attention | 24/72 | 17/72 | 22/72 | -5.6 to +11.1 pp |
| paired | mlp | 13/72 | 13/72 | 13/72 | +0.0 to +0.0 pp |
| bilinear | matmul | 15/72 | 18/72 | 15/72 | -4.2 to +4.2 pp |
| bilinear | attention | 17/72 | 17/72 | 18/72 | -13.9 to +9.7 pp |
| bilinear | mlp | 13/72 | 13/72 | 13/72 | +0.0 to +0.0 pp |
| text | matmul | 14/72 | 14/72 | 14/72 | +0.0 to +0.0 pp |
| text | attention | 17/72 | 17/72 | 17/72 | +0.0 to +0.0 pp |
| text | mlp | 13/72 | 17/72 | 13/72 | +0.0 to +0.0 pp |
| base text | matmul | 18/72 | — | 18/72 | +0.0 to +0.0 pp |
| base text | attention | 24/72 | — | 24/72 | +0.0 to +0.0 pp |
| base text | mlp | 18/72 | — | 17/72 | -2.8 to +5.6 pp |

## Encoder-only controls

The small MLP control learned directly from the same train/test operands and bins. The bilinear variant adds each paired product explicitly, so it tests what happens when the encoder exposes the needed multiplication. Its training schedule differs from Qwen's. The deterministic analytical computation reproduces every target by construction and is used only to verify the labels.

| Operation | Raw operands | Bilinear features | Bilinear shuffled |
|---|---:|---:|---:|
| matmul | 33/72 | 53/72 | 17/72 |
| attention | 38/72 | 48/72 | 27/72 |
| mlp | 61/72 | 68/72 | 12/72 |

The bilinear Qwen run did not improve correct-versus-shuffled accuracy on any operation. Despite explicit product features and joint encoder/LoRA training, held-out prediction remains insensitive to the correct operands. Stage 3 remains paused; this result does not validate numerical understanding or autonomous evidence retrieval.
