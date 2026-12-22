---
id: getting-started
title: Build and first simulation
description: Build the library, train a model and create a session.
section: User guide
order: 1
revision: 2
parent: overview
---

## Build {#build}

Requirements: CMake ≥ 3.23, Ninja, a C++20 compiler (MSVC 2022, GCC ≥ 12, Clang ≥ 16), a CyNNL 0.4.2
(or later) checkout next to this repository (`../CyNNL`, or `-DCYNNL_DIR=...`, or an installed package with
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

## First model and session {#first-session}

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

Check every returned `Result` or `Status` before accessing its value. The abbreviated Vulkan example assumes a valid host context and a model that remains alive throughout the session. See [public API and error handling](doc:public-api#errors) for a complete CPU example.
