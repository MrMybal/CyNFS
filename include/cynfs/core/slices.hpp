// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// 2D slices of 3D fields exported as binary PPM (P6) images: density, vorticity magnitude and a
// diverging heatmap for the divergence.

#pragma once

#include "cynfs/core/types.hpp"

#include <filesystem>
#include <span>
#include <vector>

namespace cynfs {

struct SliceImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgb; // row-major, top row first

    [[nodiscard]] bool empty() const noexcept { return width == 0 || height == 0; }
};

// XY slice at z (flipped so +Y is up). `values` holds one float per cell.
[[nodiscard]] SliceImage densitySlice(const GridDims& dims, std::span<const float> density, uint32_t z,
                                      std::span<const uint32_t> solidId = {});
[[nodiscard]] SliceImage magnitudeSlice(const GridDims& dims, std::span<const float> values, uint32_t z,
                                        float maxValue, std::span<const uint32_t> solidId = {});
// Diverging blue (negative) / white / red (positive) map with symmetric range [-maxAbs, maxAbs].
[[nodiscard]] SliceImage divergingSlice(const GridDims& dims, std::span<const float> values, uint32_t z,
                                        float maxAbs, std::span<const uint32_t> solidId = {});

// Nearest-neighbour upscale (integer factor) and horizontal concatenation with a 2-px separator.
[[nodiscard]] SliceImage upscale(const SliceImage& img, uint32_t factor);
[[nodiscard]] SliceImage hconcat(std::span<const SliceImage> images);

[[nodiscard]] Status savePpm(const SliceImage& img, const std::filesystem::path& path);

} // namespace cynfs
