// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "cynfs/core/slices.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <string>

namespace cynfs {

namespace {

struct Rgb {
    float r, g, b;
};

Rgb lerpRgb(Rgb a, Rgb b, float t) { return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t}; }

// Piecewise-linear approximation of a perceptual "inferno"-like ramp.
Rgb heatRamp(float t) {
    static constexpr Rgb k[] = {{0.00f, 0.00f, 0.02f}, {0.26f, 0.04f, 0.41f}, {0.58f, 0.15f, 0.40f},
                                {0.87f, 0.32f, 0.23f}, {0.99f, 0.65f, 0.04f}, {0.99f, 1.00f, 0.64f}};
    t = (t > 0.0f ? std::min(t, 1.0f) : 0.0f) * 5.0f; // NaN gives 0: int(NaN) is no valid index
    const int i = std::min(int(t), 4);
    return lerpRgb(k[i], k[i + 1], t - float(i));
}

uint8_t u8(float v) { return uint8_t((v > 0.0f ? std::min(v, 1.0f) : 0.0f) * 255.0f + 0.5f); }

template <typename Fn>
SliceImage makeSlice(const GridDims& d, uint32_t z, std::span<const uint32_t> solid, Fn&& colorOf) {
    SliceImage img{};
    img.width = d.nx;
    img.height = d.ny;
    img.rgb.resize(size_t(d.nx) * d.ny * 3u);
    z = std::min(z, d.nz - 1u);
    for (uint32_t y = 0; y < d.ny; ++y) {
        for (uint32_t x = 0; x < d.nx; ++x) {
            const uint32_t c = d.cell(x, y, z);
            Rgb col = (!solid.empty() && solid[c] != 0u) ? Rgb{0.35f, 0.38f, 0.45f} : colorOf(c);
            const size_t o = (size_t(d.ny - 1u - y) * d.nx + x) * 3u;
            img.rgb[o + 0] = u8(col.r);
            img.rgb[o + 1] = u8(col.g);
            img.rgb[o + 2] = u8(col.b);
        }
    }
    return img;
}

} // namespace

SliceImage densitySlice(const GridDims& d, std::span<const float> density, uint32_t z, std::span<const uint32_t> solid) {
    const Rgb bg{0.02f, 0.03f, 0.06f}, smoke{0.95f, 0.93f, 0.88f};
    return makeSlice(d, z, solid, [&](uint32_t c) {
        const float t = 1.0f - std::exp(-2.5f * std::max(density[c], 0.0f));
        return lerpRgb(bg, smoke, t);
    });
}

SliceImage magnitudeSlice(const GridDims& d, std::span<const float> values, uint32_t z, float maxValue,
                          std::span<const uint32_t> solid) {
    const float inv = maxValue > 0.0f ? 1.0f / maxValue : 0.0f;
    return makeSlice(d, z, solid, [&](uint32_t c) { return heatRamp(std::sqrt(std::fabs(values[c]) * inv)); });
}

SliceImage divergingSlice(const GridDims& d, std::span<const float> values, uint32_t z, float maxAbs,
                          std::span<const uint32_t> solid) {
    const float inv = maxAbs > 0.0f ? 1.0f / maxAbs : 0.0f;
    const Rgb neg{0.13f, 0.35f, 0.80f}, mid{0.97f, 0.97f, 0.97f}, pos{0.80f, 0.15f, 0.15f};
    return makeSlice(d, z, solid, [&](uint32_t c) {
        const float t = std::clamp(values[c] * inv, -1.0f, 1.0f);
        return t < 0.0f ? lerpRgb(mid, neg, -t) : lerpRgb(mid, pos, t);
    });
}

SliceImage upscale(const SliceImage& img, uint32_t f) {
    if (f <= 1u || img.empty()) return img;
    SliceImage o{};
    o.width = img.width * f;
    o.height = img.height * f;
    o.rgb.resize(size_t(o.width) * o.height * 3u);
    for (uint32_t y = 0; y < o.height; ++y) {
        for (uint32_t x = 0; x < o.width; ++x) {
            const size_t s = (size_t(y / f) * img.width + x / f) * 3u, d = (size_t(y) * o.width + x) * 3u;
            o.rgb[d] = img.rgb[s];
            o.rgb[d + 1] = img.rgb[s + 1];
            o.rgb[d + 2] = img.rgb[s + 2];
        }
    }
    return o;
}

SliceImage hconcat(std::span<const SliceImage> images) {
    SliceImage o{};
    if (images.empty()) return o;
    constexpr uint32_t sep = 2u;
    for (const auto& i : images) {
        o.width += i.width;
        o.height = std::max(o.height, i.height);
    }
    o.width += sep * uint32_t(images.size() - 1);
    o.rgb.assign(size_t(o.width) * o.height * 3u, 255u);
    uint32_t x0 = 0;
    for (const auto& i : images) {
        for (uint32_t y = 0; y < i.height; ++y) {
            std::copy_n(i.rgb.begin() + std::ptrdiff_t(size_t(y) * i.width * 3u), size_t(i.width) * 3u,
                        o.rgb.begin() + std::ptrdiff_t((size_t(y) * o.width + x0) * 3u));
        }
        x0 += i.width + sep;
    }
    return o;
}

Status savePpm(const SliceImage& img, const std::filesystem::path& path) {
    if (img.empty()) return Status::error(StatusCode::InvalidArgument, "savePpm: empty image");
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return Status::error(StatusCode::IoError, "savePpm: cannot open " + path.string());
    const std::string header = "P6\n" + std::to_string(img.width) + " " + std::to_string(img.height) + "\n255\n";
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    f.write(reinterpret_cast<const char*>(img.rgb.data()), static_cast<std::streamsize>(img.rgb.size()));
    if (!f) return Status::error(StatusCode::IoError, "savePpm: write failed");
    return Status::success();
}

} // namespace cynfs
