// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// cynfs-bench: GPU timings (VkTimestampProfiler) of one simulation step at 32^3 / 64^3 / 128^3 for
//   Jacobi-60 (quality reference), Jacobi-4, CyNFS tiny + 4 polish, CyNFS balanced + 4 polish and the
//   Mode 2 latent step, with the divergence left after projection; optional PPM slices.
//
//   cynfs-bench [--grids 32,64,128] [--steps 50] [--warmup 20] [--scene plume|obstacle|plume-obstacle]
//               [--model file.cynfs] [--save-model file.cynfs] [--dump-slices <dir>] [--dump-grid 64]
//               [--dump-steps 150] [--markdown <file.md>]

#include "cynfs/core/format.hpp"
#include "cynfs/core/scene.hpp"
#include "cynfs/core/slices.hpp"
#include "cynfs/train/trainer.hpp"
#include "cynfs/vk/vk_session.hpp"

#include "cynnl/vk/headless_host.hpp"
#include "cynnl/vk/profiler.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace cynfs;

namespace {

struct Args {
    std::vector<uint32_t> grids{32, 64, 128};
    uint32_t steps = 50;
    uint32_t warmup = 20;
    std::string scene = "plume-obstacle";
    std::string model;
    std::string saveModel;
    std::string dump;
    uint32_t dumpGrid = 64;
    uint32_t dumpSteps = 150;
    std::string markdown;
};

void usage() {
    std::puts("usage: cynfs-bench [--grids 32,64,128] [--steps N] [--warmup N] [--scene plume|obstacle|plume-obstacle]\n"
              "                   [--model file.cynfs] [--save-model file.cynfs] [--dump-slices dir]\n"
              "                   [--dump-grid N] [--dump-steps N] [--markdown file.md]");
}

bool parseArgs(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        const char* v = nullptr;
        if (k == "--help" || k == "-h") return false;
        if (!(v = next())) return false;
        if (k == "--grids") {
            a.grids.clear();
            std::stringstream ss(v);
            std::string t;
            while (std::getline(ss, t, ',')) a.grids.push_back(uint32_t(std::stoul(t)));
        } else if (k == "--steps") a.steps = uint32_t(std::stoul(v));
        else if (k == "--warmup") a.warmup = uint32_t(std::stoul(v));
        else if (k == "--scene") a.scene = v;
        else if (k == "--model") a.model = v;
        else if (k == "--save-model") a.saveModel = v;
        else if (k == "--dump-slices") a.dump = v;
        else if (k == "--dump-grid") a.dumpGrid = uint32_t(std::stoul(v));
        else if (k == "--dump-steps") a.dumpSteps = uint32_t(std::stoul(v));
        else if (k == "--markdown") a.markdown = v;
        else return false;
    }
    return !a.grids.empty() && a.steps > 0;
}

SceneParams sceneFromName(const std::string& n) {
    SceneParams s{};
    s.windX = 0.1f;
    if (n == "plume") s.preset = ScenePreset::RisingPlume;
    else if (n == "obstacle") s.preset = ScenePreset::MovingObstacle;
    else s.preset = ScenePreset::PlumeAroundObstacle;
    return s;
}

#define CHECK_OK(expr)                                                                         \
    do {                                                                                       \
        const auto _st = (expr);                                                               \
        if (!_st.ok()) {                                                                       \
            std::fprintf(stderr, "cynfs-bench: %s failed: %s\n", #expr, _st.message.c_str());  \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

struct Config {
    std::string name;
    SimMode mode = SimMode::NeuralPressureProjection;
    PressureSolver solver = PressureSolver::Jacobi;
    uint32_t iterations = 60;
    uint32_t polish = 4;
    const NfsModel* model = nullptr;
    vk::NeuralInferPath path = vk::NeuralInferPath::Batch;
};

vk::VkNfsSession makeSession(cynnl::vk::HeadlessHost& host, const Config& c, const SceneParams& sc, const GridDims& d) {
    vk::VkNfsSessionCreateInfo ci{};
    ci.dims = d;
    ci.boundary = evaluateScene(sc, d, 0.0f).boundary;
    ci.params = defaultSimParams(sc.preset);
    ci.mode = c.mode;
    ci.solver = c.solver;
    ci.iterations = c.iterations;
    ci.polishIterations = c.polish;
    ci.model = c.model;
    ci.neuralPath = c.path;
    auto r = vk::VkNfsSession::create(host.ctx(), ci);
    CHECK_OK(r.status());
    if (c.model != nullptr) CHECK_OK(r.value().uploadModel(host.queue(), host.commandPool(), *c.model));
    return std::move(r.value());
}

void applyScene(vk::VkNfsSession& s, const SceneParams& sc) {
    const SceneFrame f = evaluateScene(sc, s.dims(), s.time());
    s.setBoundary(f.boundary);
    s.setSources(f.sources);
    s.setObstacles(f.obstacles);
    s.setLatentControls(f.controls);
}

void run(cynnl::vk::HeadlessHost& host, vk::VkNfsSession& s, const SceneParams& sc, uint32_t steps) {
    Status rec = Status::success();
    CHECK_OK(host.submitAndWait([&](VkCommandBuffer cmd) {
        for (uint32_t i = 0; i < steps && rec.ok(); ++i) {
            applyScene(s, sc);
            rec = s.recordStep(cmd);
        }
    }));
    CHECK_OK(rec);
}

struct Timing {
    double stepMs = 0.0, pressureMs = 0.0;
    double stageMs[5] = {}; // neural: pyramid, features, inference, scatter, polish
    StepStats stats{};
};

Timing timeSession(cynnl::vk::HeadlessHost& host, vk::VkNfsSession& s, const SceneParams& sc, uint32_t steps) {
    const bool latent = s.desc().mode == SimMode::NeuralLatentFluid;
    const bool neural = !latent && s.desc().solver == PressureSolver::Neural;
    const uint32_t perStep = latent ? 2u : (neural ? 6u + vk::VkNfsSession::kNeuralStageQueries : 6u);
    auto pr = cynnl::vk::VkTimestampProfiler::create(host.ctx(), steps * perStep);
    CHECK_OK(pr.status());
    cynnl::vk::VkTimestampProfiler& prof = pr.value();
    Status rec = Status::success();
    CHECK_OK(host.submitAndWait([&](VkCommandBuffer cmd) {
        prof.reset(cmd, steps * perStep);
        for (uint32_t i = 0; i < steps && rec.ok(); ++i) {
            applyScene(s, sc);
            const uint32_t q = i * perStep;
            prof.writeTimestamp(cmd, q);
            if (latent) {
                rec = s.recordLatentStep(cmd);
                prof.writeTimestamp(cmd, q + 1);
            } else {
                if (rec.ok()) rec = s.recordBeginStep(cmd);
                prof.writeTimestamp(cmd, q + 1);
                if (rec.ok()) rec = s.recordAdvect(cmd);
                prof.writeTimestamp(cmd, q + 2);
                if (rec.ok()) rec = s.recordPrepareProjection(cmd);
                prof.writeTimestamp(cmd, q + 3);
                if (neural) s.setNeuralStageProfiler(&prof, q + 6);
                if (rec.ok()) rec = s.recordSolvePressure(cmd);
                prof.writeTimestamp(cmd, q + 4);
                if (rec.ok()) rec = s.recordProject(cmd);
                prof.writeTimestamp(cmd, q + 5);
            }
            s.endStep();
        }
    }));
    CHECK_OK(rec);
    auto ticks = prof.readResults(steps * perStep);
    CHECK_OK(ticks.status());
    Timing t{};
    for (uint32_t i = 0; i < steps; ++i) {
        const uint64_t* q = ticks.value().data() + size_t(i) * perStep;
        t.stepMs += prof.ticksToMs(q[0], q[latent ? 1 : 5]);
        if (!latent) t.pressureMs += prof.ticksToMs(q[3], q[4]);
        if (neural)
            for (int k = 0; k < 5; ++k) t.stageMs[k] += prof.ticksToMs(q[6 + k], q[7 + k]);
    }
    t.stepMs /= steps;
    t.pressureMs /= steps;
    for (double& v : t.stageMs) v /= steps;
    s.setNeuralStageProfiler(nullptr, 0);
    if (!latent) CHECK_OK(s.readStats(host.queue(), host.commandPool(), t.stats));
    return t;
}

// Deep copy (NfsModel owns move-only CpuNetworks): through the .cynfs serialisation.
NfsModel cloneModel(const NfsModel& m) {
    auto bytes = serializeModel(m);
    CHECK_OK(bytes.status());
    auto r = deserializeModel(bytes.value());
    CHECK_OK(r.status());
    return std::move(r.value());
}

// --- Models --------------------------------------------------------------------------------------
NfsModel trainPressure(NeuralPreset preset, const train::PressureDataset& data) {
    NfsModel m{};
    train::PressureTrainOptions o{};
    o.preset = preset;
    o.steps = 1500;
    o.batchSize = 8192;
    o.learningRate = 2e-3f;
    o.backend = train::Backend::Auto;
    auto r = train::trainPressureModel(data, o, m, [](const std::string& msg) { 
        if (msg.find("falling back") != std::string::npos) std::printf("  [train] %s\n", msg.c_str());
    });
    CHECK_OK(r.status());
    std::printf("  %-8s trained on %s: %u steps in %.2f s, loss %.4g -> %.4g\n", neuralPresetName(preset),
                r.value().backend.c_str(), r.value().steps, r.value().seconds, r.value().first.total,
                r.value().last.total);
    return m;
}

void trainLatent(NfsModel& m) {
    train::LatentDatasetOptions d{};
    d.latentDims = {16, 16, 16};
    SceneParams a{}, b{}, c{};
    a.preset = ScenePreset::RisingPlume;
    b.preset = ScenePreset::RisingPlume;
    b.windX = 0.25f;
    c.preset = ScenePreset::RisingPlume;
    c.inflow = 0.7f;
    c.windZ = -0.15f;
    d.scenes = {a, b, c};
    d.frames = 80;
    train::LatentTrainOptions t{};
    t.latentDim = 32;
    t.hiddenWidth = 64;
    t.steps = 2000;
    t.batchSize = 128;
    auto r = train::trainLatentModel(d, t, m);
    CHECK_OK(r.status());
    std::printf("  latent   K %u on 16^3: PCA error %.4f, rollout error %.4f, loss %.4g -> %.4g\n",
                r.value().latentDim, r.value().pcaReconstructionError, r.value().rolloutError,
                r.value().train.first.total, r.value().train.last.total);
}

// --- Slices -----------------------------------------------------------------------------------------
std::vector<uint32_t> solidIds(cynnl::vk::HeadlessHost& host, const vk::VkNfsSession& s) {
    std::vector<float> f;
    CHECK_OK(s.downloadField(host.queue(), host.commandPool(), vk::Field::SolidId, f));
    std::vector<uint32_t> ids(f.size());
    for (size_t i = 0; i < f.size(); ++i) ids[i] = std::bit_cast<uint32_t>(f[i]);
    return ids;
}

void dumpSlices(cynnl::vk::HeadlessHost& host, const Args& a, const SceneParams& sc, const NfsModel& model) {
    namespace fs = std::filesystem;
    fs::create_directories(a.dump);
    const GridDims d{a.dumpGrid, a.dumpGrid, a.dumpGrid};
    const uint32_t z = d.nz / 2;
    const uint32_t scale = std::max(1u, 512u / d.nx);
    std::printf("\n== slices (%ux%ux%u, %s, %u steps, z = %u) -> %s\n", d.nx, d.ny, d.nz, scenePresetName(sc.preset),
                a.dumpSteps, z, a.dump.c_str());

    const Config gt{"jacobi-60", SimMode::NeuralPressureProjection, PressureSolver::Jacobi, 60, 0, &model};
    const Config j4{"jacobi-4", SimMode::NeuralPressureProjection, PressureSolver::Jacobi, 4, 0, &model};
    const Config nn{"cynfs+4", SimMode::NeuralPressureProjection, PressureSolver::Neural, 0, 4, &model};
    FluidState snapshot;
    uint64_t snapshotFrame = 0;
    for (const auto& [cfg, file] : {std::pair{&gt, "gt_smoke_60jac.ppm"}, std::pair{&j4, "jacobi_4_only.ppm"},
                                    std::pair{&nn, "cynfs_pressure_4polish.ppm"}}) {
        vk::VkNfsSession s = makeSession(host, *cfg, sc, d);
        run(host, s, sc, a.dumpSteps);
        FluidState st;
        CHECK_OK(s.downloadState(host.queue(), host.commandPool(), st));
        const auto ids = solidIds(host, s);
        CHECK_OK(savePpm(upscale(densitySlice(d, st.density, z, ids), scale), fs::path(a.dump) / file));
        double mass = 0.0;
        for (float v : st.density) mass += v;
        std::printf("  %-26s %-10s smoke mass %.1f\n", file, cfg->name.c_str(), mass);
        if (cfg == &gt) {
            snapshot = st;
            snapshotFrame = s.frame();
        }
    }
    // Divergence left by each solver on the same u* (one step from the reference state).
    std::vector<SliceImage> tiles;
    std::vector<std::vector<float>> divs;
    std::vector<uint32_t> ids;
    for (const Config* cfg : {&j4, &nn, &gt}) {
        vk::VkNfsSession s = makeSession(host, *cfg, sc, d);
        CHECK_OK(s.uploadState(host.queue(), host.commandPool(), snapshot));
        for (uint64_t i = 0; i < snapshotFrame; ++i) s.endStep();
        run(host, s, sc, 1);
        std::vector<float> div;
        CHECK_OK(s.downloadField(host.queue(), host.commandPool(), vk::Field::DivergenceAfter, div));
        for (float& v : div) v = std::fabs(v);
        divs.push_back(std::move(div));
        ids = solidIds(host, s);
        StepStats stt{};
        CHECK_OK(s.readStats(host.queue(), host.commandPool(), stt));
        std::printf("  divergence after %-10s max %.4f  rms %.5f  (u*: max %.4f)\n", cfg->name.c_str(), stt.after.maxAbs,
                    stt.after.rms, stt.before.maxAbs);
    }
    float vmax = 0.0f;
    const size_t slice = size_t(d.nx) * d.ny;
    for (size_t i = size_t(z) * slice; i < size_t(z + 1) * slice; ++i) vmax = std::max(vmax, divs[0][i]);
    for (const auto& dv : divs) tiles.push_back(upscale(magnitudeSlice(d, dv, z, vmax, ids), scale));
    CHECK_OK(savePpm(hconcat(tiles), fs::path(a.dump) / "divergence_heatmap.ppm"));
    std::printf("  divergence_heatmap.ppm     |div| after projection: jacobi-4 | cynfs+4 | jacobi-60 (same scale %.4f)\n",
                vmax);
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0); // progress visible in CI logs and on crashes
    Args a;
    if (!parseArgs(argc, argv, a)) {
        usage();
        return 2;
    }
    cynnl::vk::HeadlessHostOptions ho{};
    ho.printDeviceSummary = true;
    auto hr = cynnl::vk::HeadlessHost::create(ho);
    if (!hr.ok()) {
        std::fprintf(stderr, "cynfs-bench: no Vulkan device (%s)\n", hr.status().message.c_str());
        return 1;
    }
    cynnl::vk::HeadlessHost& host = *hr.value();
    const SceneParams sc = sceneFromName(a.scene);

    // Models: tiny + balanced pressure predictors and a latent model.
    NfsModel tiny{}, balanced{}, latent{};
    if (!a.model.empty()) {
        auto m = loadModel(a.model);
        CHECK_OK(m.status());
        if (m.value().hasPressure) {
            balanced = cloneModel(m.value());
            tiny = cloneModel(m.value());
            std::printf("loaded %s (pressure preset %s)\n", a.model.c_str(), neuralPresetName(m.value().pressure.preset));
        }
        if (m.value().hasLatent) latent = cloneModel(m.value());
    }
    if (!balanced.hasPressure || !latent.hasLatent) std::puts("== training models (no --model given)");
    if (!balanced.hasPressure) {
        train::DatasetOptions d{};
        d.dims = {32, 32, 32};
        SceneParams p1{}, p2{}, p3{}, p4{};
        p1.preset = ScenePreset::RisingPlume;
        p2.preset = ScenePreset::PlumeAroundObstacle;
        p2.windX = 0.1f;
        p3.preset = ScenePreset::MovingObstacle;
        p4.preset = ScenePreset::PlumeAroundObstacle;
        p4.windX = -0.15f;
        p4.obstaclePhase = 1.3f;
        d.scenes = {p1, p2, p3, p4};
        d.warmupSteps = 8;
        d.steps = 64;
        d.sampleEvery = 4;
        const auto t0 = std::chrono::steady_clock::now();
        auto data = train::generatePressureDataset(d);
        CHECK_OK(data.status());
        std::printf("  dataset: %zu projection problems at 32^3 (PCG ground truth) in %.1f s\n",
                    data.value().samples.size(),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        tiny = trainPressure(NeuralPreset::Tiny, data.value());
        balanced = trainPressure(NeuralPreset::Balanced, data.value());
    }
    if (!latent.hasLatent) trainLatent(latent);
    if (!a.saveModel.empty()) {
        NfsModel combined = cloneModel(balanced);
        combined.hasLatent = true;
        combined.latent = latent.latent;
        combined.basis = latent.basis;
        combined.stepper = cloneModel(latent).stepper;
        CHECK_OK(saveModel(combined, a.saveModel));
        std::printf("  saved %s\n", a.saveModel.c_str());
    }

    const std::vector<Config> configs = {
        {"jacobi-60", SimMode::NeuralPressureProjection, PressureSolver::Jacobi, 60, 0, nullptr},
        {"jacobi-4", SimMode::NeuralPressureProjection, PressureSolver::Jacobi, 4, 0, nullptr},
        {"cynfs-tiny+4", SimMode::NeuralPressureProjection, PressureSolver::Neural, 0, 4, &tiny},
        {"cynfs-balanced+4", SimMode::NeuralPressureProjection, PressureSolver::Neural, 0, 4, &balanced},
        {"cynfs-tiny+4 inline", SimMode::NeuralPressureProjection, PressureSolver::Neural, 0, 4, &tiny,
         vk::NeuralInferPath::Inline},
        {"cynfs-bal+4 inline", SimMode::NeuralPressureProjection, PressureSolver::Neural, 0, 4, &balanced,
         vk::NeuralInferPath::Inline},
        {"latent (mode 2)", SimMode::NeuralLatentFluid, PressureSolver::Jacobi, 0, 0, &latent},
    };

    // GPU clock warm-up (the first timed configuration would otherwise run at idle clocks).
    {
        const GridDims wd{a.grids.back(), a.grids.back(), a.grids.back()};
        vk::VkNfsSession w = makeSession(host, configs[0], sc, wd);
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 2.0) run(host, w, sc, 10);
    }

    std::vector<std::string> breakdown;
    std::ostringstream md;
    md << std::fixed << std::setprecision(4);
    md << "| grid | method | ms / step | pressure ms | residual ‖Ap+d‖/‖d‖ | rms div after |\n";
    md << "|---:|---|---:|---:|---:|---:|\n";
    std::printf("\n== %s, %u warm-up + %u timed steps per configuration (GPU timestamps)\n", scenePresetName(sc.preset),
                a.warmup, a.steps);
    std::printf("%-6s %-18s %10s %12s %10s %14s\n", "grid", "method", "ms/step", "pressure ms", "residual", "rms div after");
    for (uint32_t g : a.grids) {
        const GridDims d{g, g, g};
        for (const Config& c : configs) {
            vk::VkNfsSession s = makeSession(host, c, sc, d);
            run(host, s, sc, a.warmup);
            const Timing t = timeSession(host, s, sc, a.steps);
            const bool latentMode = c.mode == SimMode::NeuralLatentFluid;
            char line[256];
            if (latentMode) {
                std::snprintf(line, sizeof(line), "%-6u %-18s %10.4f %12s %10s %14s", g, c.name.c_str(), t.stepMs, "-",
                              "-", "-");
                md << "| " << g << "³ | " << c.name << " | " << t.stepMs << " | – | – | – |\n";
            } else {
                std::snprintf(line, sizeof(line), "%-6u %-18s %10.4f %12.4f %10.4f %14.6f", g, c.name.c_str(), t.stepMs,
                              t.pressureMs, t.stats.solverResidual, t.stats.after.rms);
                md << "| " << g << "³ | " << c.name << " | " << t.stepMs << " | " << t.pressureMs << " | "
                   << t.stats.solverResidual << " | " << t.stats.after.rms << " |\n";
            }
            std::puts(line);
            if (c.solver == PressureSolver::Neural && !latentMode) {
                char b[256];
                std::snprintf(b, sizeof(b), "%-6u %-20s %9.4f %9.4f %9.4f %9.4f %9.4f", g, c.name.c_str(), t.stageMs[0],
                              t.stageMs[1], t.stageMs[2], t.stageMs[3], t.stageMs[4]);
                breakdown.emplace_back(b);
            }
        }
    }
    std::printf("\n== neural pressure breakdown (ms)\n%-6s %-20s %9s %9s %9s %9s %9s\n", "grid", "method", "pyramid",
                "features", "inference", "scatter", "polish");
    for (const auto& b : breakdown) std::puts(b.c_str());
    if (!a.markdown.empty()) {
        std::ofstream f(a.markdown);
        f << md.str();
        std::printf("wrote %s\n", a.markdown.c_str());
    }
    if (!a.dump.empty()) dumpSlices(host, a, sc, balanced);
    return 0;
}
