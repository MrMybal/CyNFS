# CyNFS 0.2.0

[Français](VERSION.fr.md) · [README](README.md)

Source distribution of the C++20 fluid library. CyNNL ≥ 0.4.2 is a separate dependency; the documentation reader uses CyDoc 0.2.0.

## Changes since 0.1.0

To do when updating:

- CyNNL 0.4.2 or later is required. CyNFS imports it with `cynnl_import()`, so that several libraries built on CyNNL fit in one build. `CYNFS_DOCTEST_DIR` is gone.
- Recompile the shaders if you ship your own `.spv` files: the bindings of `nfs_advect` (12 buffers, 20 bytes of push constants) and `nfs_divergence` (9 buffers) changed.
- `.cynfs` files keep version 1 and still load. Latent models saved before 0.2.0 do not hold the duration of a transition: they run one transition per step, as before. Train them again to follow `dt`.

API:

- The setters of both sessions return a `Status`. They refuse, and keep the previous value, when a number is NaN or infinite, when there are more than 8 sources or 8 obstacles, when the obstacle mask is smaller than the grid, when an obstacle has an unknown shape or when a latent code is too short.
- New: `reset()`, `checkState()`, `VkNfsSession::statsBuffer()`, `checkStepStats()`, `validateModel()`, `validateLatent()`, `latentTransitions()`, `LatentModelInfo::transitionDt`, `PressureSolveResult::diverged`.
- `step()` returns `OutOfRange` when the state is no longer finite or when PCG diverged.
- `time()` and the time given to `evaluateScene()` are `double`.
- `buildObstacleField()` and `applySourcesAndForces()` return a `Status`, `makeGpuScene()` a `Result<GpuScene>`.

Results:

- PCG solves scenes with sealed air pockets, where it used to blow up. Its result no longer depends on the number of threads; its last bits can differ from 0.1.0.
- The latent mode moves at the speed it was trained at, whatever `dt`. Loading refuses a model with unusable statistics.
- MacCormack advection computes each backtrace once: the same bits on the CPU, last bits different on the GPU. At 64³ on the reference machine, about 56 → 28 ms on the CPU and 0.18 → 0.12 ms on an RTX 3090.
- The first GPU step of a scene with an inflow no longer depends on the timing of the device.
- `saveModel()` and `savePpm()` replace the file in one go: a failed save keeps the previous one.

## Included

- CPU Eulerian simulation, PCG/Jacobi/Red-Black Gauss-Seidel and neural pressure projection.
- Optional Vulkan sessions, Slang kernels, batch and inline inference.
- Pressure and latent training, PCA latent dynamics and versioned `.cynfs` files with CRC32.
- Host allocator/task integration, benchmark tools and an English/French local manual.

## Known limitations

- Neural pressure requires 2–4 Jacobi polish sweeps and does not replace a converged reference solve. Jacobi-60 is often preferable on small grids.
- Advection is not mass-conservative; closed-ceiling plumes can lose density.
- PCG is CPU-only. Batch inference needs feature scratch proportional to cell count; inline inference can be substantially slower.
- Models require training data representative of the intended scenes. Latent dynamics are approximate and limited by their training and latent-grid resolution.
- Uniform cubic cells, smoke/gas only, no free surface, single GPU.

See the [manual](Documentation/Documentation.html#/en/overview/limitations) for details and the [issue tracker](https://github.com/MrMybal/CyNFS/issues) for reported problems.
