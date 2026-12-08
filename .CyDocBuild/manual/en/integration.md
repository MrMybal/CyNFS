---
id: integration
title: Engine integration
description: Share the host Vulkan device, memory and task system.
section: User guide
order: 6
revision: 1
parent: overview
---

## Host resources {#host}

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
