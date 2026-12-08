# CyNFS — Cy Neural Fluid Simulation

Standalone, engine-agnostic C++20 library for **real-time neural 3D Eulerian smoke / gas simulation**,
built on [CyNNL 0.4.0](../CyNNL) (its only dependency). 100 % C++20 + Slang + Vulkan 1.3/1.4 —
no Python, no PyTorch, no CUDA. MIT licensed, clean-room implementation.

Two simulation modes:

| Mode | What it does | Cost (RTX 3090, 128³) |
|---|---|---|
| **1 — `NeuralPressureProjection`** | A complete Eulerian simulator (MAC grid, MacCormack advection, buoyancy, vorticity confinement, analytic and host obstacles) whose Poisson solve is replaced by a small CyNNL MLP fed with a multi-scale divergence pyramid, followed by 2–4 Jacobi polish sweeps. | pressure 1.85 ms (Jacobi-60: 2.55 ms) |
| **2 — `NeuralLatentFluid`** | Reduced dynamics: a PCA latent state `z` (K ≤ 56) advanced by a CyNNL stepper MLP, decoded and trilinearly upsampled to the output grid. | 0.28 ms / step |

Everything runs on the CPU too (`CpuNfsSession`, bit-for-bit the same formulas), and a CPU-only,
Vulkan-free build (`-DCYNFS_ENABLE_VULKAN=OFF`) is a first-class, CI-tested configuration.

---

## Contents

- [Build](#build)
- [Targets](#targets)
- [Quick start](#quick-start)
- [Mode 1 in detail](#mode-1--neural-pressure-projection)
- [Mode 2 in detail](#mode-2--neural-latent-fluid)
- [Training](#training)
- [The `.cynfs` file format](#the-cynfs-file-format)
- [Engine integration](#engine-integration)
- [Results](#results)
- [Known limitations](#known-limitations)
- [Tests and CI](#tests-and-ci)

---

## Build

Requirements: CMake ≥ 3.23, Ninja, a C++20 compiler (MSVC 2022, GCC ≥ 12, Clang ≥ 16), a CyNNL 0.4.0
checkout next to this repository (`../CyNNL`, or `-DCYNNL_DIR=...`, or an installed package with
`-DCYNFS_USE_INSTALLED_CYNNL=ON`). The Vulkan build also needs the Vulkan headers/loader; `slangc` is
resolved by CyNNL's `cynnl_resolve_slangc()` (`CYNNL_SLANGC_PATH`, Cyngine toolchain, `VULKAN_SDK`,
`SLANG_ROOT`, or download).

```powershell
cmake --preset cpu-release        # CPU only: cynfs_core, cynfs_train, cynfs-train, cynfs-tests-cpu
cmake --build --preset cpu-release
ctest --preset cpu-release

cmake --preset vk-release         # + cynfs_vk, cynfs-tests-vulkan, cynfs-bench
cmake --build --preset vk-release
ctest --preset vk-release
```

| Option | Default | Meaning |
|---|---|---|
| `CYNFS_ENABLE_VULKAN` | `ON` | Build `cynfs_vk` (Vulkan 1.3/1.4 + Slang). `OFF` = headless CPU build, no Vulkan anywhere. |
| `CYNFS_EMBED_SPIRV` | `ON` | Embed the compiled SPIR-V in `cynfs_vk` (otherwise load `.spv` files through `SpirvLibrary`). |
| `CYNFS_BUILD_TRAINER_CLI` / `_TESTS` / `_BENCHMARKS` | top level | Optional targets. |
| `CYNFS_WARNINGS_AS_ERRORS` | `OFF` | `/WX` / `-Werror` (on in CI). |
| `CYNFS_INSTALL` | `OFF` | Install rules + `CyNFSConfig.cmake` (requires an installed CyNNL). |

> **MSVC in a non-English locale + Ninja:** if the build prints `Remarque : inclusion du fichier`
> (or another localized `/showIncludes` line), Ninja is not tracking header dependencies and stale
> objects can survive a header change. Configure and build with `set VSLANG=1033` (English compiler
> messages) in the developer prompt.

## Targets

| Target | Kind | Content |
|---|---|---|
| `cynfs::core` (`cynfs_core`) | library, no Vulkan | grid / MAC layout, scenes, CPU solver (MacCormack, PCG, Jacobi, Red-Black GS), divergence pyramid and features, CPU pressure predictor, latent PCA, physics loss, `.cynfs` I/O, PPM slices, `CpuNfsSession` |
| `cynfs::train` (`cynfs_train`) | library | dataset generation (PCG ground truth), pressure trainer (CPU and GPU Split Forward/Backward), latent trainer |
| `cynfs-train` | CLI | `--backend auto\|gpu\|cpu --mode pressure\|latent\|both --preset tiny\|balanced ...` |
| `cynfs::vk` (`cynfs_vk`) | library | `VkNfsSession`, 21 Slang compute kernels, `shaders/public/cynfs.slang` |
| `cynfs-tests-cpu` / `cynfs-tests-vulkan` | doctest | see [Tests](#tests-and-ci) |
| `cynfs-bench` | executable | timings, residuals, PPM slices, markdown table |

## Quick start

Train a model (GPU when available, CPU otherwise):

```powershell
.\build\vk-release\cynfs-train.exe --mode both --preset tiny --grid 32 --steps 1500 --out smoke.cynfs
```

Run it on the GPU inside an existing Vulkan application:

```cpp
#include "cynfs/vk/vk_session.hpp"
#include "cynfs/core/scene.hpp"

auto model = cynfs::loadModel("smoke.cynfs");                        // Result<NfsModel>
cynnl::vk::VkContext ctx = /* cynnl::vk::VkContext::create(ExternalVkContext{...}) */;

cynfs::vk::VkNfsSessionCreateInfo ci{};
ci.dims = {128, 128, 128};
ci.mode = cynfs::SimMode::NeuralPressureProjection;
ci.solver = cynfs::PressureSolver::Neural;   // or Jacobi / RedBlackGaussSeidel
ci.polishIterations = 4;
ci.model = &model.value();
auto session = cynfs::vk::VkNfsSession::create(ctx, ci);
session.value().uploadModel(queue, commandPool, model.value());

// Every frame, in the engine's own command buffer:
session.value().setSources(sources);       // std::span<const SourceDesc>
session.value().setObstacles(obstacles);   // std::span<const ObstacleDesc>
session.value().recordStep(cmd);           // or recordBeginStep / recordAdvect / recordPrepareProjection /
                                           //    recordSolvePressure / recordProject + endStep()
// Read the density / velocity buffers directly (session.densityBuffer(), ...) for rendering.
```

The CPU path is the same with `cynfs::CpuNfsSession::create(desc, &model)` and `step()`.

## Mode 1 — neural pressure projection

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

### GPU inference paths

`VkNfsSessionCreateInfo::neuralPath`:

- **`Batch`** (default for `Auto`): one kernel writes the feature rows (64 cells per workgroup,
  transposed through shared memory so pyramid reads and feature writes are coalesced), then
  `VkNetwork::recordInfer` (CyNNL picks CoopVec / CoopMat / FP16 for the device), then a scatter kernel
  applies `p = q · s · K`. Costs `cells × F × 4` bytes of scratch.
- **`Inline`**: a single fused kernel calls `cynnlEvalInline` per cell (FP16), no scratch buffers.
  Measured 3–4.5× slower than `Batch` on an RTX 3090 (per-thread feature/hidden arrays spill), kept
  for memory-constrained hosts and as a validation path.

Both match `CpuPressurePredictor` (FP16 emulation) to ≈1e-3 relative.

## Mode 2 — neural latent fluid

- **Encoder/decoder**: PCA of packed states `x = [density, u, v, w]` on a small latent grid (16³ by
  default), K principal directions (K ≤ 56), stored as mean + K×S basis.
- **Stepper**: CyNNL MLP `Δz = f(z_norm, controls)` with 6 controls (inflow, wind X/Z, obstacle
  position); `z` is clamped to the observed range ± a margin, which keeps long rollouts bounded.
- **GPU step**: one inline-evaluated stepper kernel (one workgroup), a decode kernel (`x = mean + Bᵀ z`),
  and a trilinear upsample of density and cell velocity to the output grid.
- Mode 2 is a cheap, plausible-looking approximation for distant / background volumes, not a solver:
  it only reproduces dynamics close to its training scenes.

## Training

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

## The `.cynfs` file format

Version 1, little-endian, every CRC checked on load (`StatusCode::ChecksumMismatch`):

```
Header (64 bytes)
  char  magic[8]        "CYNFS\0\r\n"
  u32   formatVersion   1
  u32   flags           bit 0: pressure model, bit 1: latent model
  u32   sectionCount
  u32   headerSize      64
  u64   totalFileSize
  u32   payloadCrc32    CRC32 (IEEE) of bytes [headerSize, totalFileSize)
  u32   headerCrc32     CRC32 of bytes [0, 36)
  u8    reserved[24]
Section table (sectionCount × 32 bytes)
  char tag[4]; u32 flags; u64 offset (64-byte aligned); u64 byteSize; u32 crc32; u32 reserved
Sections
  PINF  pressure model info (64 bytes: levels, preset, output scale K, polish, λ, trained dims)
  PNET  CyNNL .cynnl network bytes (EMA weights included)
  LINF  latent model info (64 bytes)
  LMEA  float[S] mean      LBAS float[K·S] basis      LSTA float[5·K] eigenvalues, zMin, zMax, zStd, dStd
  LNET  CyNNL .cynnl bytes of the latent stepper
```

API: `serializeModel`, `deserializeModel`, `saveModel`, `loadModel` (`cynfs/core/format.hpp`).

## Engine integration

CyNFS follows the CyNNL 0.4 conventions; it never creates a Vulkan device, a thread or a window:

- **Vulkan**: sessions take a `cynnl::vk::VkContext`, typically built from the engine's device with
  `VkContext::create(ExternalVkContext{...})`. All work is *recorded* into the engine's command
  buffers (`record*`); the synchronous helpers (`step`, `uploadModel`, `download*`, `readStats`) take a
  queue + command pool for tools and tests. Descriptor sets use push descriptors / static bindings
  (no per-frame arena). Model upload size is reported by `modelUploadStagingBytes()` for hosts that
  manage their own staging (`StagingRange`).
- **Shaders**: the SPIR-V is embedded by default; `SpirvLibrary` (`IShaderBinarySource`) loads or
  overrides programs (`loadDirectory`, `add`). Every kernel is compiled with
  `-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`. `shaders/public/cynfs.slang`
  (module `cynfs`) exposes the grid structs and all helpers (indices, trilinear sampling, obstacle
  tests, Poisson stencil, pyramid features, `cynfsCellFeature(s)`) so an engine shader can sample or
  extend the simulation.
- **CPU threads**: all CPU loops of `cynfs_core`/`cynfs_train` go through `cynnl::parallelFor` /
  `parallelReduce`, so a host `cynnl::IParallelExecutor` installed with `cynnl::setParallelExecutor`
  runs them on the engine's task system.
- **Host memory**: the networks of an `NfsModel` live in CyNNL containers, routed to the engine heap by
  `cynnl::setHostAllocator` (`tests/cpu/test_integration.cpp` checks both conventions).
- **Profiling**: `VkNfsSession::setNeuralStageProfiler(profiler, firstQuery)` writes 6 timestamps
  around the neural sub-stages (pyramid, features, inference, scatter, polish).

## Results

RTX 3090, Windows, release build, scene `plume-obstacle` (moving cylinder in a rising plume, wind
0.1), 20 warm-up + 100 timed steps, GPU timestamps. The pressure models were trained by the bench at
**32³** (4 scenes, 64 PCG problems, 1500 GPU steps each ≈0.4 s) and are used unchanged at 64³ and 128³.
*Residual* = ‖A p + d‖ / ‖d‖ after the solve (lower is better), *rms div* = rms divergence after
projection. Reproduce with
`cynfs-bench --steps 100 --warmup 20 --markdown results.md --dump-slices slices`.

| grid | method | ms / step | pressure ms | residual | rms div after |
|---:|---|---:|---:|---:|---:|
| 32³ | Jacobi-60 | 0.186 | 0.125 | 0.028 | 0.0010 |
| 32³ | Jacobi-4 | 0.071 | 0.010 | 0.405 | 0.0138 |
| 32³ | **CyNFS tiny + 4** | 0.133 | 0.067 | 0.125 | 0.0046 |
| 32³ | **CyNFS balanced + 4** | 0.136 | 0.075 | 0.118 | 0.0043 |
| 32³ | Latent (mode 2) | 0.167 | – | – | – |
| 64³ | Jacobi-60 | 0.553 | 0.251 | 0.067 | 0.0028 |
| 64³ | Jacobi-4 | 0.325 | 0.019 | 0.532 | 0.0206 |
| 64³ | **CyNFS tiny + 4** | 0.562 | 0.264 | 0.172 | 0.0069 |
| 64³ | **CyNFS balanced + 4** | 0.629 | 0.328 | 0.146 | 0.0058 |
| 64³ | Latent (mode 2) | 0.264 | – | – | – |
| 128³ | Jacobi-60 | 4.829 | 2.554 | 0.234 | 0.0074 |
| 128³ | Jacobi-4 | 2.495 | 0.182 | 0.640 | 0.0285 |
| 128³ | **CyNFS tiny + 4** | 4.141 | **1.850** | 0.293 | 0.0091 |
| 128³ | **CyNFS balanced + 4** | 4.556 | 2.276 | **0.247** | 0.0076 |
| 128³ | Latent (mode 2) | 0.277 | – | – | – |

Inline path (fused `cynnlEvalInline`), pressure ms: 0.18 / 0.27 (32³), 0.93 / 1.35 (64³),
7.05 / 10.31 (128³) for tiny / balanced — same residuals as the batch path.

Neural pressure breakdown at 128³ (tiny, batch): pyramid 0.07 ms, features 0.84 ms, inference
0.72 ms, scatter 0.03 ms, 4 polish sweeps 0.18 ms.

**Reading the numbers honestly**

- On the same budget of 4 Jacobi sweeps, the prediction cuts the residual by 2.2–3.6× and the rms
  divergence by 3–3.7×.
- Against Jacobi-60 the neural solve is **cheaper at 128³** (1.85 vs 2.55 ms, balanced 2.28 ms) with a
  residual close to it (0.25 vs 0.23 for balanced). At 32³–64³ Jacobi-60 is 2–4× more accurate for a
  cost that is equal (64³) or only 2× higher (32³, 0.13 vs 0.07 ms): on small grids 60 sweeps
  converge well and fixed costs dominate.
- A model trained at 32³ generalises to 64³ / 128³ without retraining (the features are normalised
  and resolution-independent), but the error grows with resolution like that of any fixed-cost solver.
- Without polish the prediction alone leaves a residual of ≈0.68 at 64³: the network gives the
  low-frequency structure, the polish sweeps remove the high-frequency error. 2–4 sweeps are part of
  the method, not an option.
- The latent mode (K = 32, 16³ latent grid) costs 0.17–0.28 ms per step at any output resolution,
  under the 0.3 ms target, with at best the detail of its 16³ latent grid (free-rollout density error
  ≈0.6 relative on a training scene: plausible motion, not an accurate trajectory).

**Slices** (`--dump-slices`, 64³, 150 steps, z = 32): `gt_smoke_60jac.ppm`, `jacobi_4_only.ppm`,
`cynfs_pressure_4polish.ppm` and `divergence_heatmap.ppm` (|div| after projection from the same `u*`,
same colour scale: Jacobi-4 | CyNFS + 4 | Jacobi-60). Divergence max / rms after projection:

| | Jacobi-4 | CyNFS + 4 | Jacobi-60 |
|---|---:|---:|---:|
| max \|div\| | 0.356 | 0.163 | 0.045 |
| rms div | 0.0098 | 0.0059 | 0.0029 |
| smoke mass after 150 steps | 6482 | 6986 | 7715 |

## Known limitations

- **Quality ceiling**: CyNFS + 4 is better than the same number of Jacobi sweeps, but not better than a
  converged solver; at small grids Jacobi-60 is the better choice. Use the neural path for large grids
  or a fixed per-frame budget.
- **Mass loss**: semi-Lagrangian / MacCormack advection is not conservative; a plume against a closed
  ceiling slowly loses smoke (less divergence-free projections lose more, see the masses above).
- **PCG is CPU-only** (`VkNfsSession::setSolver(Pcg)` is refused); it is the training ground truth.
- **Inline inference is slow** on current drivers (local-array spills); `Batch` is the default and
  needs `cells × (8L+4) × 4` bytes (≈300 MB at 128³ for L = 4).
- **Scenes**: training covers the built-in presets (rising plume, moving obstacle, plume around an
  obstacle). Very different setups (strong inflows, thin obstacles) need their own dataset.
- **Mode 2** is limited to the dynamics of its training scenes and to the resolution of its latent
  grid; it has no obstacles of its own beyond the controls.
- Uniform cubic cells only; no free surface (smoke / gas only); single-GPU.

## Tests and CI

`cynfs-tests-cpu` (17 test cases): `.cynfs` round trip and CRC corruption detection, the loss and its
finite-difference gradient check (double), pyramid levels and feature layout, PCG divergence-free
(< 1e-4) with obstacles and open faces, Jacobi / RB-GS monotonic, mass conservation in a closed box,
200-step stability of every scene, CPU training beats Jacobi with the same sweeps, latent training and
rollout, host executor / host allocator integration.

`cynfs-tests-vulkan` (9 test cases, skipped without a device): CPU/GPU parity of one step of every
scene at 64³ (≈1e-6 relative), 10-step trajectories (semi-Lagrangian and MacCormack), Red-Black GS,
neural inference (inline and batch, ≈1e-3); Jacobi-4 vs Jacobi-60 vs CyNFS + 4 on the same `u*` at
64³; 300 frames of every scene with Jacobi-4 and CyNFS + 4; Mode 2 parity and a 300-frame rollout; GPU
training at 16³ (matches the CPU trainer) and 32³.

GitHub Actions (`.github/workflows/ci.yml`): CPU headless on Ubuntu 24.04 and Windows 2022 (release and
debug, warnings as errors, `cynfs-train` smoke run), and Vulkan on Mesa Lavapipe with validation layers
(all tests, GPU training smoke run, bench smoke run with slices).

## License

MIT — see [LICENSE](LICENSE).
