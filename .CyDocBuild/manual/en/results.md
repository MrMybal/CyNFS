---
id: results
title: Performance and visual results
description: Compare solve time, residuals and smoke slices.
section: User guide
order: 7
revision: 2
parent: overview
---

## Reference measurements {#measurements}

The following measurements accompany the original CyNFS 0.1.0 implementation. They describe the stated machine and scene; reproduce the benchmark on your target before choosing a solver. Since then, version 0.2.0 made MacCormack advection about 38% shorter on this GPU (0.183 → 0.115 ms at 64³, 1.43 → 0.89 ms at 128³); the table was not measured again.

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

## Smoke slice {#smoke}

Real benchmark output: the neural pressure model followed by four Jacobi sweeps, a 64³ grid after 150 steps, central Z slice. This is a slice of the density field rather than a volume renderer.

```image
{"id":"smoke-slice","src":"assets/neural-pressure.png","alt":"Central density slice of a rising plume around an obstacle, neural pressure with four Jacobi sweeps","controls":"minimal"}
```

## Divergence comparison {#divergence}

The same intermediate velocity and color scale, from left to right: Jacobi-4, CyNFS + 4, Jacobi-60. Brighter regions indicate larger absolute divergence.

```image
{"id":"divergence-slice","src":"assets/divergence-comparison.png","alt":"Absolute divergence comparison: Jacobi-4, CyNFS plus four sweeps, Jacobi-60","controls":"minimal"}
```
