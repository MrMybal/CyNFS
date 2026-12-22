---
id: troubleshooting
title: Troubleshooting
description: Resolve build, model-loading and simulation problems.
section: User guide
order: 9
revision: 2
parent: getting-started
---

## Resolve a problem {#symptoms}

| Symptom | Check and remedy |
| --- | --- |
| CMake cannot find CyNNL | Put the CyNNL ≥ 0.4.2 checkout in `../CyNNL`, pass `-DCYNNL_DIR=...`, or use an installed package with `-DCYNFS_USE_INSTALLED_CYNNL=ON`. |
| No Vulkan SDK/device available | Select `cpu-release` or configure `-DCYNFS_ENABLE_VULKAN=OFF`. Vulkan and Slang are optional for the CPU library. |
| `slangc` is missing | Set `CYNNL_SLANGC_PATH` to an existing compiler or configure the SDK resolution described in the build guide. |
| Header edits do not rebuild on MSVC/Ninja | Set `VSLANG=1033` before configuring and building; reconfigure in a fresh build directory if stale objects remain. |
| A neural session cannot be created | Check the model load result and whether the file contains the pressure or latent model required by the selected mode. Keep the model alive. |
| `ChecksumMismatch` while loading | Obtain or save a valid `.cynfs` file; do not edit the binary or skip CRC verification. |
| A setter returns `InvalidArgument` | The message names the value: NaN or infinite number, more than 8 sources or 8 obstacles, mask smaller than the grid. The previous value is still in use. |
| `step()` returns `OutOfRange` | The state is no longer finite, or PCG diverged. Call `reset()` and look for an extreme velocity, buoyancy or `dt`. |
| GPU rejects PCG | Use Jacobi, Red-Black Gauss-Seidel or neural pressure on GPU. PCG is CPU-only. |
| Neural pressure is slow or memory is high | Prefer `Batch` for throughput. Its feature scratch scales with cell count; `Inline` reduces scratch but is slower on the reference RTX 3090. |
| Smoke drifts or loses mass | Check boundaries, sources, solver residual and Jacobi polish count. Advection is not mass-conservative. A neural prediction needs 2–4 polish sweeps. |
| Latent output differs from the intended motion | Use training scenes close to the desired controls and increase the latent resolution/dimension within supported limits. This mode is an approximation rather than a physical reference. |

See [known limitations](doc:overview#limitations) and [solver measurements](doc:results#measurements) when choosing a quality budget.
