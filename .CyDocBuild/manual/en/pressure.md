---
id: pressure
title: Neural pressure projection
description: Follow the Eulerian pipeline and choose an inference path.
section: User guide
order: 2
revision: 2
parent: overview
---

## Pipeline {#pipeline}

One step (`recordStep` = the five stages, each also recordable on its own):

1. **Begin** — rasterise analytic obstacles (sphere, Z-cylinder, box; velocity = translation + rotation)
   and the optional host solid mask into a solid-id field and a packed Poisson stencil; vorticity
   confinement from the incoming velocity; inject sources (density/temperature `max`, prescribed
   velocity); buoyancy `dt · 0.5 (F_a + F_b)` on faces.
2. **Advect** — MacCormack (BFECC-style correction, clamped to the 8-corner min/max of the source,
   then dissipation) or semi-Lagrangian, RK2 backtrace, always with the start-of-step velocity;
   then boundary conditions (walls, open faces, inflow, solid face velocities).
3. **Prepare projection** — divergence `d` of `u*` and its statistics (max |d| via a GPU atomic).
4. **Solve pressure** — `A p = −d` with `p` kinematic and dt-scaled (`u = u* − ∇p`), Neumann at walls and
   solids, Dirichlet ghosts at open faces:
   - **pyramid**: level 0 = `d / s` (`s = max |d|`) and a solid indicator; each coarser level is the mean
     of its existing children (up to 6 levels);
   - **features** (8 L + 4 = 36 for L = 4): 7 trilinear samples (centre ± 1 per axis) of each level,
     L solid fractions, open-face proximity `d/(d+16)` and 3 wall proximities `d/(d+8)`;
   - **network**: CyNNL MLP, *Tiny* 2×16 or *Balanced* 2×32 (ReLU, Identity encoding), output `q`,
     `p = q · s · K` (K stored in the model);
   - **polish**: 2–4 damped Jacobi sweeps starting from the prediction.
5. **Project** — `u = u* − ∇p` on fluid faces, boundary conditions again, divergence-after statistics.

The reference solvers are a Jacobi-preconditioned **PCG** (CPU, the training ground truth), damped
**Jacobi** and **Red-Black Gauss-Seidel** (CPU and GPU).

An air pocket without any open face (a closed room) has a solution only if the mean of its divergence is
zero. PCG removes that mean pocket by pocket, so the cells of a pocket whose volume changes keep a small
uniform divergence. If PCG still diverges, `solvePressure()` and `step()` return `OutOfRange`.

## GPU inference paths {#inference}

`VkNfsSessionCreateInfo::neuralPath`:

- **`Batch`** (default for `Auto`): one kernel writes the feature rows (64 cells per workgroup,
  transposed through shared memory so pyramid reads and feature writes are coalesced), then
  `VkNetwork::recordInfer` (CyNNL picks CoopVec / CoopMat / FP16 for the device), then a scatter kernel
  applies `p = q · s · K`. Costs `cells × F × 4` bytes of scratch.
- **`Inline`**: a single fused kernel calls `cynnlEvalInline` per cell (FP16), no scratch buffers.
  Measured 3–4.5× slower than `Batch` on an RTX 3090 (per-thread feature/hidden arrays spill), kept
  for memory-constrained hosts and as a validation path.

Both match `CpuPressurePredictor` (FP16 emulation) to ≈1e-3 relative.
