// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Declarative list of all CyNFS Vulkan compute programs compiled by Slang.
// Every shader is compiled with:
//   -profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name
//
// CYNFS_PROGRAM(name, source, entry, profile, capabilities, defines)

CYNFS_PROGRAM(nfs_obstacles, "nfs_obstacles.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_stencil, "nfs_stencil.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_vorticity, "nfs_vorticity.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_inject, "nfs_inject.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_forces, "nfs_forces.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_advect, "nfs_advect.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_boundary, "nfs_boundary.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_divergence, "nfs_divergence.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_jacobi, "nfs_jacobi.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_rbgs, "nfs_rbgs.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_project, "nfs_project.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_pyramid_init, "nfs_pyramid_init.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_pyramid_down, "nfs_pyramid_down.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_pressure_nn, "nfs_pressure_nn.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_pressure_scatter, "nfs_pressure_scatter.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_features, "nfs_features.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_loss_grad, "nfs_loss_grad.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_gather, "nfs_gather.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_latent_step, "nfs_latent_step.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_latent_decode, "nfs_latent_decode.slang", "main", "spirv_1_6", "", "")
CYNFS_PROGRAM(nfs_latent_upsample, "nfs_latent_upsample.slang", "main", "spirv_1_6", "", "")
