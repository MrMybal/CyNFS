---
id: overview
title: Overview
description: Choose a simulation mode and understand its limits.
section: User guide
order: 0
revision: 1
---

## Choose a simulation mode {#modes}

CyNFS 0.1.0 is a standalone C++20 library for 3D Eulerian smoke and gas simulation, built on [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL). It offers a CPU reference and an optional Slang / Vulkan 1.3/1.4 runtime. It does not require Python, PyTorch or CUDA.

| Mode | What it does | Cost (RTX 3090, 128³) |
|---|---|---|
| **1 — `NeuralPressureProjection`** | A complete Eulerian simulator (MAC grid, MacCormack advection, buoyancy, vorticity confinement, analytic and host obstacles) whose Poisson solve is replaced by a small CyNNL MLP fed with a multi-scale divergence pyramid, followed by 2–4 Jacobi polish sweeps. | pressure 1.85 ms (Jacobi-60: 2.55 ms) |
| **2 — `NeuralLatentFluid`** | Reduced dynamics: a PCA latent state `z` (K ≤ 56) advanced by a CyNNL stepper MLP, decoded and trilinearly upsampled to the output grid. | 0.28 ms / step |

The simulation also runs on the CPU (`CpuNfsSession`, the same formulas, with CPU/GPU rounding differences), and a CPU-only,
Vulkan-free build (`-DCYNFS_ENABLE_VULKAN=OFF`) is a first-class, CI-tested configuration.


[Build and run your first session](doc:getting-started#build), then read [engine integration](doc:integration#host).

## Targets {#targets}

| Target | Kind | Content |
|---|---|---|
| `cynfs::core` (`cynfs_core`) | library, no Vulkan | grid / MAC layout, scenes, CPU solver (MacCormack, PCG, Jacobi, Red-Black GS), divergence pyramid and features, CPU pressure predictor, latent PCA, physics loss, `.cynfs` I/O, PPM slices, `CpuNfsSession` |
| `cynfs::train` (`cynfs_train`) | library | dataset generation (PCG ground truth), pressure trainer (CPU and GPU Split Forward/Backward), latent trainer |
| `cynfs-train` | CLI | `--backend auto\|gpu\|cpu --mode pressure\|latent\|both --preset tiny\|balanced ...` |
| `cynfs::vk` (`cynfs_vk`) | library | `VkNfsSession`, 21 Slang compute kernels, `shaders/public/cynfs.slang` |
| `cynfs-tests-cpu` / `cynfs-tests-vulkan` | doctest | CPU and Vulkan validation executables |
| `cynfs-bench` | executable | timings, residuals, PPM slices, markdown table |

## Known limitations {#limitations}

- **Quality ceiling**: CyNFS + 4 is better than the same number of Jacobi sweeps, but not better than a
  converged solver; at small grids Jacobi-60 is the better choice. Use the neural path for large grids
  or a fixed per-frame budget.
- **Mass loss**: semi-Lagrangian / MacCormack advection is not conservative; a plume against a closed
  ceiling slowly loses smoke. See the [mass comparison](doc:results#measurements).
- **PCG is CPU-only** (`VkNfsSession::setSolver(Pcg)` is refused); it is the training ground truth.
- **Inline inference is slow** on current drivers (local-array spills); `Batch` is the default and
  needs `cells × (8L+4) × 4` bytes (≈300 MB at 128³ for L = 4).
- **Scenes**: training covers the built-in presets (rising plume, moving obstacle, plume around an
  obstacle). Very different setups (strong inflows, thin obstacles) need their own dataset.
- **Mode 2** is limited to the dynamics of its training scenes and to the resolution of its latent
  grid; it has no obstacles of its own beyond the controls.
- Uniform cubic cells only; no free surface (smoke / gas only); single-GPU.

## License {#license}

CyNFS and CyNNL use the MIT license. Preserve their copyright notices. The optional Vulkan build also uses Vulkan-Headers, volk and the Slang compiler; test builds use doctest. The manual uses CyDoc 0.2.0 with the licenses in `DocData/assets/licenses/`. See the repository LICENSE and README for the component license index.
