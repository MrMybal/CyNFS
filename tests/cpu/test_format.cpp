// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "test_helpers.hpp"

#include "cynfs/core/format.hpp"

#include <doctest/doctest.h>

#include <cstring>
#include <filesystem>

using namespace cynfs;
using namespace cynfs_test;

namespace {

NfsModel makeModel(bool pressure, bool latent) {
    NfsModel m{};
    if (pressure) {
        auto net = cynnl::CpuNetwork::create(makePressureNetworkConfig(NeuralPreset::Tiny, 4, 11));
        REQUIRE(net.ok());
        m.pressureNet = std::move(net.value());
        m.pressure.pyramidLevels = 4;
        m.pressure.preset = NeuralPreset::Tiny;
        m.pressure.outputScale = 3.25f;
        m.pressure.defaultPolishIterations = 3;
        m.pressure.trainedDims = {24, 20, 16};
        m.hasPressure = true;
    }
    if (latent) {
        NfsModel l = makeLatentModel();
        m.latent = l.latent;
        m.basis = std::move(l.basis);
        m.stepper = std::move(l.stepper);
        m.hasLatent = true;
    }
    return m;
}

} // namespace

TEST_CASE("format: .cynfs round trip keeps every field and network bit-exact") {
    const NfsModel m = makeModel(true, true);
    auto bytes = serializeModel(m);
    REQUIRE(bytes.ok());
    CHECK(bytes.value().size() % 64u == 0u);
    auto back = deserializeModel(bytes.value());
    REQUIRE(back.ok());
    const NfsModel& r = back.value();
    CHECK(r.hasPressure);
    CHECK(r.hasLatent);
    CHECK(r.pressure.outputScale == doctest::Approx(3.25f));
    CHECK(r.pressure.defaultPolishIterations == 3u);
    CHECK(r.pressure.trainedDims == GridDims{24, 20, 16});
    CHECK(r.pressure.preset == NeuralPreset::Tiny);
    CHECK(r.latent.latentDims == GridDims{4, 4, 4});
    CHECK(r.latent.transitionDt == 0.5f);
    CHECK(r.basis.basis == m.basis.basis);
    CHECK(r.basis.mean == m.basis.mean);
    CHECK(r.basis.dStd == m.basis.dStd);
    REQUIRE(r.pressureNet.mlpMasterParams().size() == m.pressureNet.mlpMasterParams().size());
    CHECK(std::memcmp(r.pressureNet.mlpEmaParams().data(), m.pressureNet.mlpEmaParams().data(),
                      m.pressureNet.mlpEmaParams().size() * sizeof(float)) == 0);
    CHECK(r.stepper.outputDim() == 5u);
    // Re-serialisation is byte-identical.
    auto again = serializeModel(r);
    REQUIRE(again.ok());
    CHECK(again.value() == bytes.value());
}

TEST_CASE("format: CRC32 detects corruption anywhere") {
    const NfsModel m = makeModel(true, false);
    auto bytes = serializeModel(m);
    REQUIRE(bytes.ok());
    const auto& good = bytes.value();
    // Header field (covered by the header CRC).
    {
        auto bad = good;
        bad[9] ^= 0x01;
        auto r = deserializeModel(bad);
        CHECK_FALSE(r.ok());
        CHECK(r.status().code == StatusCode::ChecksumMismatch);
    }
    // Payload bytes (section data, table).
    for (size_t pos : {size_t(70), good.size() / 2, good.size() - 80}) {
        auto bad = good;
        bad[pos] ^= 0x5A;
        auto r = deserializeModel(bad);
        CHECK_FALSE(r.ok());
        CHECK(r.status().code == StatusCode::ChecksumMismatch);
    }
    // Truncation and bad magic.
    {
        auto bad = good;
        bad.resize(bad.size() - 64);
        CHECK_FALSE(deserializeModel(bad).ok());
        auto bad2 = good;
        bad2[0] = 'X';
        auto r = deserializeModel(bad2);
        CHECK_FALSE(r.ok());
        CHECK(r.status().code == StatusCode::InvalidFormat);
    }
}

TEST_CASE("format: a save replaces the previous file in one go, never in place") {
    // Written in place, the previous model was lost as soon as the save started. A second name of the
    // same file shows it: it must keep the previous bytes.
    const auto dir = std::filesystem::temp_directory_path() / "cynfs_test_atomic_save";
    std::filesystem::remove_all(dir);
    REQUIRE(std::filesystem::create_directories(dir));
    const auto path = dir / "model.cynfs";
    const auto previous = dir / "previous.cynfs";
    REQUIRE(saveModel(makeModel(true, false), path).ok());
    std::error_code ec;
    std::filesystem::create_hard_link(path, previous, ec);
    if (ec) {
        MESSAGE("no hard links here: test skipped");
    } else {
        REQUIRE(saveModel(makeModel(false, true), path).ok());
        auto now = loadModel(path);
        REQUIRE(now.ok());
        CHECK(now.value().hasLatent);
        auto old = loadModel(previous);
        REQUIRE(old.ok());
        CHECK(old.value().hasPressure);
        CHECK_FALSE(old.value().hasLatent);
        // No temporary file left behind.
        size_t files = 0;
        for ([[maybe_unused]] const auto& e : std::filesystem::directory_iterator(dir)) ++files;
        CHECK(files == 2u);
    }
    CHECK(saveModel(makeModel(true, false), dir / "missing" / "model.cynfs").code == StatusCode::IoError);
    CHECK(loadModel(dir / "missing.cynfs").status().code == StatusCode::IoError);
    std::filesystem::remove_all(dir);
}

TEST_CASE("format: save / load through a file") {
    const NfsModel m = makeModel(false, true);
    const auto path = std::filesystem::temp_directory_path() / "cynfs_test_model.cynfs";
    REQUIRE(saveModel(m, path).ok());
    auto r = loadModel(path);
    REQUIRE(r.ok());
    CHECK_FALSE(r.value().hasPressure);
    CHECK(r.value().hasLatent);
    CHECK(r.value().basis.zStd == m.basis.zStd);
    std::filesystem::remove(path);
    CHECK_FALSE(loadModel(path).ok());
}
