---
id: latent
title: Neural latent fluid
description: Use reduced dynamics for background smoke volumes.
section: User guide
order: 3
revision: 1
parent: overview
---

## Reduced dynamics {#dynamics}

- **Encoder/decoder**: PCA of packed states `x = [density, u, v, w]` on a small latent grid (16³ by
  default), K principal directions (K ≤ 56), stored as mean + K×S basis.
- **Stepper**: CyNNL MLP `Δz = f(z_norm, controls)` with 6 controls (inflow, wind X/Z, obstacle
  position); `z` is clamped to the observed range ± a margin, which keeps long rollouts bounded.
- **GPU step**: one inline-evaluated stepper kernel (one workgroup), a decode kernel (`x = mean + Bᵀ z`),
  and a trilinear upsample of density and cell velocity to the output grid.
- Mode 2 is a cheap, plausible-looking approximation for distant / background volumes, not a solver:
  it only reproduces dynamics close to its training scenes.
