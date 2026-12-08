---
id: training
title: Train pressure and latent models
description: Generate reference data and train with CPU or Vulkan.
section: User guide
order: 4
revision: 1
parent: overview
---

## Train a model {#train}

```text
cynfs-train --backend auto|gpu|cpu   --mode pressure|latent|both   --preset tiny|balanced
            --grid N --scenes plume,obstacle,plume-obstacle --sim-steps N --sample-every N
            --steps N --batch N --lr F --lambda F --polish N
            --latent-grid N --latent-dim K --latent-frames N --latent-steps N
            --in FILE --out FILE
```

**Dataset** — scenes are simulated with the PCG solver; every `sample-every` steps the projection
problem (`d`, solid field, stencil, PCG pressure) is stored.

**Loss** (per cell, `n_f` fluid cells, network output `q`, normalised target `q_GT = p_PCG / (s K)`):

```
r    = d / s + K · A q                       (normalised divergence left after projection)
L    = w_L2 / n_f · Σ (q − q_GT)²  +  λ / n_f · Σ r²
∂L/∂q = 2 w_L2 / n_f · (q − q_GT)  +  2 λ K / n_f · Aᵀ r     (A symmetric)
```

The gradient is verified against central finite differences in double precision
(`tests/cpu/test_loss_grad.cpp`). Training samples a batch of cells per step
(`batchCell(seed, i, N)`, PCG hash, identical on CPU and GPU) and passes `∂L/∂q` to CyNNL as an
external-loss host/device gradient:

- **CPU**: `CpuNetwork` forward/backward with external gradients.
- **GPU**: Split Forward/Backward — per sample the features kernel, `recordInfer` of the full grid,
  two loss/gradient passes (`A q`, then `Aᵀ r` + partial loss sums), a gather of the batch rows, then
  `recordTrainForward` + `recordTrainBackward(gradScale = N/B)`. 1500 steps at 32³ take ≈0.4 s on an
  RTX 3090 (≈10 s on the CPU). Same initial weights and batches as the CPU trainer: the first loss
  agrees within 2 %.

The **latent model** is trained on simulated frames of the scenes: PCA, then the stepper on
consecutive latent pairs (L2); the report includes the PCA reconstruction error and the error of a free
rollout of the first training scene (relative, on density).
