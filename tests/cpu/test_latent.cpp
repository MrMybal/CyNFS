// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "test_helpers.hpp"

#include "cynnl/core/serializer.hpp"

#include <doctest/doctest.h>

#include <cstring>
#include <functional>
#include <limits>

using namespace cynfs;
using namespace cynfs_test;

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

// Latent code after `steps` steps of `dt`.
std::vector<float> codeAfter(const NfsModel& model, float dt, uint32_t steps) {
    CpuSessionDesc d{};
    d.dims = {8, 8, 8};
    d.mode = SimMode::NeuralLatentFluid;
    d.params.dt = dt;
    auto sr = CpuNfsSession::create(d, &model);
    REQUIRE(sr.ok());
    for (uint32_t i = 0; i < steps; ++i) REQUIRE(sr.value().step().ok());
    return {sr.value().latent().begin(), sr.value().latent().end()};
}

// Overwrites 4 bytes of a section of a .cynfs file and makes every CRC right again.
void patchSection(std::vector<uint8_t>& file, const char* tag, size_t offset, float value) {
    uint32_t count = 0;
    std::memcpy(&count, file.data() + 16, 4);
    for (uint32_t i = 0; i < count; ++i) {
        uint8_t* e = file.data() + 64 + size_t(i) * 32;
        if (std::memcmp(e, tag, 4) != 0) continue;
        uint64_t at = 0, size = 0;
        std::memcpy(&at, e + 8, 8);
        std::memcpy(&size, e + 16, 8);
        REQUIRE(offset + 4 <= size);
        std::memcpy(file.data() + at + offset, &value, 4);
        const uint32_t crc = cynnl::crc32(std::span<const uint8_t>(file).subspan(at, size));
        std::memcpy(e + 24, &crc, 4);
        const uint32_t payload = cynnl::crc32(std::span<const uint8_t>(file).subspan(64));
        std::memcpy(file.data() + 32, &payload, 4);
        const uint32_t header = cynnl::crc32(std::span<const uint8_t>(file).subspan(0, 36));
        std::memcpy(file.data() + 36, &header, 4);
        return;
    }
    FAIL("section not found: " << tag);
}

} // namespace

TEST_CASE("latent: B3: the fluid moves at the trained speed whatever the time step") {
    // Each step used to run one learned transition: twice too fast at 120 Hz, twice too slow at 30 Hz.
    NfsModel m = makeLatentModel(); // one transition = 0.5
    const std::vector<float> want = codeAfter(m, 0.5f, 12);
    CHECK(want != codeAfter(m, 0.5f, 11));
    CHECK(codeAfter(m, 0.25f, 24) == want);
    CHECK(codeAfter(m, 0.25f, 23) == codeAfter(m, 0.5f, 11)); // held until the transition is due
    CHECK(codeAfter(m, 1.0f, 6) == want);
    CHECK(codeAfter(m, 0.75f, 8) == want);
    // 60 Hz for a model trained at 30 Hz: neither time step is exact in float.
    m.latent.transitionDt = 1.0f / 30.0f;
    CHECK(codeAfter(m, 1.0f / 60.0f, 600) == codeAfter(m, 1.0f / 30.0f, 300));
    // File of CyNFS 0.1: unknown trained time step, one transition per step as before.
    m.latent.transitionDt = 0.0f;
    CHECK(codeAfter(m, 0.25f, 12) == want);
}

TEST_CASE("latent: B3: transitions neither drift nor run away") {
    LatentModelInfo info{};
    info.transitionDt = 1.0f / 30.0f;
    double pending = 0.0;
    uint64_t total = 0, most = 0;
    for (int i = 0; i < 360000; ++i) { // one hour at 100 Hz
        const uint64_t n = latentTransitions(info, 0.01f, pending).value();
        most = std::max(most, n);
        total += n;
    }
    CHECK(most == 1u);
    CHECK(total >= 107999u);
    CHECK(total <= 108001u);
    pending = 0.01;
    CHECK(latentTransitions(info, 1000.0f, pending).status().code == StatusCode::InvalidArgument);
    CHECK(pending == 0.01);
    CHECK(latentTransitions(info, -5.0f, pending).value() == 0u); // time does not run backwards
    CHECK(pending == 0.0);

    const NfsModel m = makeLatentModel();
    CpuSessionDesc d{};
    d.dims = {8, 8, 8};
    d.mode = SimMode::NeuralLatentFluid;
    d.params.dt = 1000.0f;
    auto sr = CpuNfsSession::create(d, &m);
    REQUIRE(sr.ok());
    CHECK(sr.value().step().code == StatusCode::InvalidArgument);
    CHECK(sr.value().frame() == 0u);
}

TEST_CASE("latent: B3: reset() also forgets the time that waits for a transition") {
    const NfsModel m = makeLatentModel();
    CpuSessionDesc d{};
    d.dims = {8, 8, 8};
    d.mode = SimMode::NeuralLatentFluid;
    d.params.dt = 0.3f;
    auto sr = CpuNfsSession::create(d, &m);
    REQUIRE(sr.ok());
    CpuNfsSession& s = sr.value();
    const auto run = [&] {
        for (int i = 0; i < 3; ++i) REQUIRE(s.step().ok()); // 0.9: one transition, 0.4 waiting
        return std::vector<float>(s.latent().begin(), s.latent().end());
    };
    const std::vector<float> first = run();
    s.reset();
    CHECK(run() == first);
}

TEST_CASE("latent: B4: a code that is too short is refused") {
    const NfsModel m = makeLatentModel();
    CpuSessionDesc d{};
    d.dims = {8, 8, 8};
    d.mode = SimMode::NeuralLatentFluid;
    auto sr = CpuNfsSession::create(d, &m);
    REQUIRE(sr.ok());
    CHECK(sr.value().setLatent(std::vector<float>(4, 0.25f)).code == StatusCode::InvalidArgument);
    CHECK(sr.value().latent()[0] != 0.25f);
    CHECK(sr.value().setLatent(std::vector<float>(5, 0.25f)).ok());
    CHECK(sr.value().latent()[4] == 0.25f);
}

TEST_CASE("latent: B3: a model with unusable statistics is refused everywhere") {
    struct Case {
        const char* name;
        std::function<void(NfsModel&)> spoil;
    };
    const Case cases[] = {
        {"zStd = 0", [](NfsModel& m) { m.basis.zStd[1] = 0.0f; }},
        {"zStd < 0", [](NfsModel& m) { m.basis.zStd[1] = -1.0f; }},
        {"zStd NaN", [](NfsModel& m) { m.basis.zStd[4] = kNaN; }},
        {"dStd infinite", [](NfsModel& m) { m.basis.dStd[0] = kInf; }},
        {"zMin > zMax", [](NfsModel& m) { m.basis.zMin[2] = 2.0f; }},
        {"zMin NaN", [](NfsModel& m) { m.basis.zMin[2] = kNaN; }},
        {"range overflows", [](NfsModel& m) { m.basis.zMin[2] = -3e38f; m.basis.zMax[2] = 3e38f; }},
        {"mean NaN", [](NfsModel& m) { m.basis.mean[9] = kNaN; }},
        {"basis infinite", [](NfsModel& m) { m.basis.basis[9] = kInf; }},
        {"density scale infinite", [](NfsModel& m) { m.latent.densityScale = kInf; }},
        {"density scale 0", [](NfsModel& m) { m.latent.densityScale = 0.0f; }},
        {"velocity scale NaN", [](NfsModel& m) { m.latent.velocityScale = kNaN; }},
        {"clamp margin < 0", [](NfsModel& m) { m.latent.clampMargin = -1.0f; }},
        {"clamp margin NaN", [](NfsModel& m) { m.latent.clampMargin = kNaN; }},
        {"transition time NaN", [](NfsModel& m) { m.latent.transitionDt = kNaN; }},
        {"transition time < 0", [](NfsModel& m) { m.latent.transitionDt = -0.5f; }},
        {"short statistics", [](NfsModel& m) { m.basis.dStd.pop_back(); }},
        {"short basis", [](NfsModel& m) { m.basis.basis.pop_back(); }},
        {"stepper of another size", [](NfsModel& m) {
             m.stepper = std::move(cynnl::CpuNetwork::create(makeLatentStepperConfig(7, 16, 3)).value());
         }},
    };
    CpuSessionDesc d{};
    d.dims = {8, 8, 8};
    d.mode = SimMode::NeuralLatentFluid;
    CHECK(validateModel(makeLatentModel()).ok());
    for (const Case& c : cases) {
        CAPTURE(c.name);
        NfsModel m = makeLatentModel();
        c.spoil(m);
        CHECK(validateModel(m).code == StatusCode::InvalidArgument);
        CHECK(serializeModel(m).status().code == StatusCode::InvalidArgument);
        CHECK(CpuNfsSession::create(d, &m).status().code == StatusCode::InvalidArgument);
    }
}

TEST_CASE("latent: B3: a file with unusable statistics is refused, an older file is not") {
    const auto good = serializeModel(makeLatentModel());
    REQUIRE(good.ok());
    const auto refused = [&](const char* tag, size_t offset, float value) {
        std::vector<uint8_t> file = good.value();
        patchSection(file, tag, offset, value);
        return deserializeModel(file).status().code == StatusCode::InvalidFormat;
    };
    const size_t K = 5; // LSTA = eigenvalues, zMin, zMax, zStd, dStd
    CHECK(refused("LSTA", 4 * (3 * K + 1), 0.0f)); // zStd
    CHECK(refused("LSTA", 4 * (1 * K + 1), 5.0f)); // zMin > zMax
    CHECK(refused("LSTA", 4 * (4 * K + 1), kNaN)); // dStd
    CHECK(refused("LINF", 16, kInf));              // densityScale
    CHECK(refused("LINF", 20, 0.0f));              // velocityScale
    CHECK(refused("LINF", 24, kNaN));              // clampMargin
    CHECK(refused("LINF", 28, kInf));              // transitionDt
    CHECK(refused("LMEA", 40, kNaN));
    // CyNFS 0.1 wrote 0 there.
    std::vector<uint8_t> old = good.value();
    patchSection(old, "LINF", 28, 0.0f);
    auto r = deserializeModel(old);
    REQUIRE(r.ok());
    CHECK(r.value().latent.transitionDt == 0.0f);
}
