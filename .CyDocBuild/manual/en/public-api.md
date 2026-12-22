---
id: public-api
title: Public API and error handling
description: Find the public headers, object lifetimes and status conventions.
section: User guide
order: 8
revision: 2
parent: integration
---

## Public headers {#headers}

| Include | Main entry points |
| --- | --- |
| `cynfs/core/types.hpp` | `GridDims`, `SimMode`, `PressureSolver`, `SimParams`, `Status`, `Result<T>`. |
| `cynfs/core/cpu_session.hpp` | `CpuSessionDesc`, `CpuNfsSession::create(desc, model)`, `step()`, staged simulation and field accessors. |
| `cynfs/core/scene.hpp` | Scene presets, sources and obstacles. |
| `cynfs/core/format.hpp` | `NfsModel`, `loadModel`, `saveModel`, serialization. |
| `cynfs/train/trainer.hpp` | `generatePressureDataset`, `trainPressureModel`, `trainPressureModelCpu`, `trainPressureModelGpu` when enabled, `evaluatePressureModel` and latent training. |
| `cynfs/vk/vk_session.hpp` | `VkNfsSessionCreateInfo`, `VkNfsSession::create(ctx, info)`, `recordStep`, `uploadModel`, output buffers. |
| `cynfs/vk/shader_source.hpp` | `IShaderBinarySource`, `SpirvLibrary`. |
| `shaders/public/cynfs.slang` | Public Slang module `cynfs`. |

`CpuNfsSession::create` returns `Result<CpuNfsSession>`; `step()` and `setSolver(...)` return `Status`. `VkNfsSession::create` returns `Result<VkNfsSession>`. Check the result before accessing `.value()`. Sessions are movable and noncopyable. A model passed by pointer must outlive the session; source and obstacle setters accept spans, return a `Status` and keep the previous value when they refuse one: a NaN or infinite number, more than 8 sources or 8 obstacles, a mask smaller than the grid. Use the public headers for exact overloads and types.

## Handle errors and start a CPU session {#errors}

This minimal program advances an empty 16³ domain with the CPU PCG solver and requires no trained model. Link it to `cynfs::core`.

```cpp
#include "cynfs/core/cpu_session.hpp"
#include "cynfs/core/scene.hpp"

int main() {
    cynfs::CpuSessionDesc desc{};
    desc.dims = {16, 16, 16};
    desc.solver = cynfs::PressureSolver::Pcg;
    auto result = cynfs::CpuNfsSession::create(desc);
    if (!result) return 1;
    auto& session = result.value();
    const auto status = session.step();
    if (!status) return 2;
    return session.frame() == 1 ? 0 : 3;
}
```

For neural pressure, load a model with a pressure network, set `solver = PressureSolver::Neural` and pass its address to `create`. For latent mode, set `mode = SimMode::NeuralLatentFluid` and use a model with latent data. A failed operation must be handled before continuing. CRC errors indicate an invalid model file; do not bypass the checks.

## Detect and recover a lost state {#recovery}

A simulation can still overflow with finite inputs. `step()` then returns `OutOfRange` on both sessions. Hosts that call the stages use `checkState()`. On Vulkan, to avoid waiting for the GPU, copy `statsBuffer()` with the frame and give the `GpuStepStats` to `cynfs::vk::checkStepStats`. Call `reset()` to restart from the initial state: the scene, the parameters, the solver and the model are kept.

## Record separate stages {#stages}

CPU order: `beginStep`, `advect`, `prepareProjection`, `solvePressure`, `project`, `endStep`. Check `solvePressure` before projecting. The Vulkan equivalents are `recordBeginStep`, `recordAdvect`, `recordPrepareProjection`, `recordSolvePressure`, `recordProject`, then `endStep`. Alternatively call `step()` on CPU or `recordStep(cmd)` on Vulkan. The host submits the GPU commands and keeps resources alive until completion.
