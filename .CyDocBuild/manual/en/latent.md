---
id: latent
title: Neural latent fluid
description: Use reduced dynamics for background smoke volumes.
section: User guide
order: 3
revision: 2
parent: overview
---

## Reduced dynamics {#dynamics}

- **Encoder/decoder**: PCA of packed states `x = [density, u, v, w]` on a small latent grid (16³ by
  default), K principal directions (K ≤ 56), stored as mean + K×S basis.
- **Stepper**: CyNNL MLP `Δz = f(z_norm, controls)` with 6 controls (inflow, wind X/Z, obstacle
  position); `z` is clamped to the observed range ± a margin, which keeps long rollouts bounded.
- **Speed**: the model stores the simulated time of one transition (`LatentModelInfo::transitionDt`).
  A step runs as many transitions as its `dt` asks for, and keeps the remainder for the next step: the
  fluid moves at its trained speed at any frame rate. At a high frame rate some steps leave `z`
  unchanged. A `dt` worth more than 64 transitions is refused. Models saved before 0.2.0 do not hold
  this time and run one transition per step.
- **GPU step**: one inline-evaluated stepper kernel (one workgroup), a decode kernel (`x = mean + Bᵀ z`),
  and a trilinear upsample of density and cell velocity to the output grid.
- Mode 2 is a cheap, plausible-looking approximation for distant / background volumes, not a solver:
  it only reproduces dynamics close to its training scenes.
