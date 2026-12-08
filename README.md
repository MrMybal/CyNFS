<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Local manual</a><br>
      <a href="https://github.com/MrMybal/CyNFS">GitHub</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNFS</strong><br><sub>Cy Neural Fluid Simulation</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.1.0</strong></a><br><strong>Source distribution</strong></p>
      <sub>C++20 · CPU · Vulkan optional</sub>
    </td>
  </tr>
</table>

<h1 align="center">CyNFS — Cy Neural Fluid Simulation</h1>

A standalone C++20 library for engine developers who need 3D Eulerian smoke and gas simulation. CyNFS combines a complete CPU reference with an optional Slang / Vulkan 1.3/1.4 runtime, using CyNNL ≥ 0.4.0 for neural inference and training. Python, PyTorch and CUDA are not required.

> **0.1.0 · Source distribution**
>
> Build from source using the commands below. Read the [version notes and known limitations](VERSION.md) and [issue tracker](https://github.com/MrMybal/CyNFS/issues) before choosing a simulation mode.

[![Central smoke-density slice from the CyNFS benchmark, neural pressure plus four Jacobi sweeps](assets/screenshots/neural-pressure.png)](assets/screenshots/neural-pressure.png)

The image is real benchmark output: central density slice of a 64³ plume around an obstacle after 150 steps, rather than a volume-rendering interface.

## Simulation modes

| Mode | Workflow | Intended use |
| --- | --- | --- |
| `NeuralPressureProjection` | MAC grid, MacCormack advection, buoyancy, vorticity, obstacles; a CyNNL MLP predicts pressure from a multiscale divergence pyramid, followed by 2–4 Jacobi polish sweeps. | A configurable pressure budget for Eulerian smoke. |
| `NeuralLatentFluid` | PCA state advanced by a CyNNL MLP, decoded and upsampled to the output grid. | Low-cost background volumes close to their training scenes. |

Use `CpuNfsSession` for the CPU path or `VkNfsSession` with the host engine’s Vulkan device and command buffers. The host also supplies its allocator and task system through CyNNL. GPU batch and inline inference, CPU/GPU training, `.cynfs` model persistence and a benchmark CLI are included.

The [bilingual manual](Documentation/Documentation.html#/en/overview) covers the algorithms, training, public API, integration, format, reference measurements and troubleshooting. Open `Documentation/Documentation.html` from a local checkout with the complete `Documentation/DocData/` directory; GitHub displays HTML files as source.

---

## Installation

This repository provides source code. The CPU configuration requires no Vulkan installation. The Vulkan runtime needs a compatible device and driver. Windows and Linux build configurations are supplied; no prebuilt application download is provided here.

## Source, build and required libraries

Requirements: CMake ≥ 3.23, Ninja, a C++20 compiler (MSVC 2022, GCC ≥ 12 or Clang ≥ 16) and CyNNL ≥ 0.4.0. On Windows, use an x64 Visual Studio developer shell and set `VSLANG=1033` for Ninja header tracking. The optional Vulkan build also resolves Vulkan headers/loader and `slangc` through CyNNL; the first configuration can require network access.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNFS.git
cd CyNFS
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
```

Use `-DCYNNL_DIR=/path/to/CyNNL` for another checkout location. To use an installed package, pass `-DCYNFS_USE_INSTALLED_CYNNL=ON`. Link `cynfs::core`, `cynfs::train`, or the optional `cynfs::vk` in an embedding CMake project. Set `CYNFS_INSTALL=ON` with installed CyNNL to install the package.

<details>
<summary>Vulkan build and model training</summary>

```sh
cmake --preset vk-release
cmake --build --preset vk-release
ctest --preset vk-release
```

Use `CYNNL_SLANGC_PATH` to choose an existing Slang compiler. `CYNFS_EMBED_SPIRV=ON` embeds shaders by default. To train a first pressure model from the CPU build:

```sh
./build/cpu-release/cynfs-train --backend cpu --mode pressure --preset tiny --grid 16 --steps 50 --out smoke.cynfs
```

On Windows, use `build/cpu-release/cynfs-train.exe`. The Vulkan build additionally supports `--backend gpu` and the `cynfs-bench` target. See the manual for full training and integration examples.

</details>

---

## License

CyNFS uses the [MIT license](LICENSE). Keep the complete dependency notices when distributing the relevant components. The table indexes their terms; it does not replace the license texts.

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [CyNNL ≥ 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | C++ runtime and neural training. |
| [Vulkan-Headers 1.4.309](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309) | [MIT / Apache-2.0 notices](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309/LICENSES) | Optional Vulkan build headers through CyNNL. |
| [volk](https://github.com/zeux/volk/tree/vulkan-sdk-1.4.309.0) | [MIT](https://github.com/zeux/volk/blob/vulkan-sdk-1.4.309.0/LICENSE.md) | Optional Vulkan loader through CyNNL. |
| [Slang 2026.23](https://github.com/shader-slang/slang/releases/tag/v2026.23) | [MIT and component notices](https://github.com/shader-slang/slang/blob/v2026.23/LICENSE) | Shader compilation; unused in CPU-only builds. |
| [doctest 2.4.11](https://github.com/doctest/doctest/tree/v2.4.11) | [MIT](https://github.com/doctest/doctest/blob/v2.4.11/LICENSE.txt) | Test builds only. |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Documentation generation and distributed reader. |
| [marked](https://github.com/markedjs/marked), [Prism](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [MIT notices](Documentation/DocData/assets/licenses/THIRD-PARTY.txt) | Documentation compilation, code highlighting and bundling; no C++ runtime dependency. |

## References and links

- [Local manual — English](Documentation/Documentation.html#/en/overview) · [Français](Documentation/Documentation.html#/fr/overview)
- [Version notes and limitations](VERSION.md)
- [CyNNL](https://github.com/MrMybal/CyNNL)
- [Repository and issues](https://github.com/MrMybal/CyNFS)
