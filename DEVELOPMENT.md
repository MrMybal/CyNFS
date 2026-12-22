# Developer checks

`cynfs-tests-cpu` (37 test cases): `.cynfs` round trip and CRC corruption detection, the loss and its
finite-difference gradient check (double), pyramid levels and feature layout, PCG divergence-free
(< 1e-4) with obstacles and open faces, Jacobi / RB-GS monotonic, mass conservation in a closed box,
200-step stability of every scene, CPU training beats Jacobi with the same sweeps, latent training and
rollout, host executor / host allocator integration; refused host values (NaN, too many sources, short
mask), sealed air pockets, reset, clock after 8 h, same PCG bits for any thread count, atomic save.

`cynfs-tests-vulkan` (15 test cases, skipped without a device): CPU/GPU parity of one step of every
scene at 64³ (≈1e-6 relative), 10-step trajectories (semi-Lagrangian and MacCormack), Red-Black GS,
neural inference (inline and batch, ≈1e-3); Jacobi-4 vs Jacobi-60 vs CyNFS + 4 on the same `u*` at
64³; 300 frames of every scene with Jacobi-4 and CyNFS + 4; Mode 2 parity and a 300-frame rollout; GPU
training at 16³ (matches the CPU trainer) and 32³; refused host values, reset, state check, first step
of a wind tunnel.

GitHub Actions (`.github/workflows/ci.yml`): CPU headless on Ubuntu 24.04 and Windows 2022 (release and
debug, warnings as errors, `cynfs-train` smoke run), and Vulkan on Mesa Lavapipe with validation layers
(all tests, GPU training smoke run, bench smoke run with slices).
