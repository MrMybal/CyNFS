# CyNFS 0.1.0

[Français](VERSION.fr.md) · [README](README.md)

Source distribution of the C++20 fluid library. CyNNL ≥ 0.4.0 is a separate dependency; the documentation reader uses CyDoc 0.2.0.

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
