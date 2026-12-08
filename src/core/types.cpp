// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "cynfs/core/types.hpp"

#include <string>

namespace cynfs {

Status validateDims(const GridDims& d) {
    auto ok = [](uint32_t n) { return n >= kMinGridDim && n <= kMaxGridDim; };
    if (!ok(d.nx) || !ok(d.ny) || !ok(d.nz)) {
        return Status::error(StatusCode::InvalidArgument,
                             "grid dimensions must be in [" + std::to_string(kMinGridDim) + ", " +
                                 std::to_string(kMaxGridDim) + "]");
    }
    if (d.faceCount() >= (1ull << 31)) {
        return Status::error(StatusCode::InvalidArgument, "grid too large");
    }
    return Status::success();
}

const char* pressureSolverName(PressureSolver s) noexcept {
    switch (s) {
    case PressureSolver::Jacobi: return "jacobi";
    case PressureSolver::RedBlackGaussSeidel: return "rbgs";
    case PressureSolver::Pcg: return "pcg";
    case PressureSolver::Neural: return "neural";
    }
    return "unknown";
}

const char* neuralPresetName(NeuralPreset p) noexcept {
    switch (p) {
    case NeuralPreset::Tiny: return "tiny";
    case NeuralPreset::Balanced: return "balanced";
    }
    return "unknown";
}

uint32_t neuralPresetWidth(NeuralPreset p) noexcept {
    return p == NeuralPreset::Tiny ? 16u : 32u;
}

} // namespace cynfs
