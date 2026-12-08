// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// cynfs-train: generates a dataset with the CPU Stable Fluids reference (PCG ground truth) and
// trains the CyNFS models, written to a .cynfs file.
//
//   cynfs-train [--backend auto|gpu|cpu] [--mode pressure|latent|both] [--preset tiny|balanced]
//               [--grid N] [--scenes plume,obstacle,plume-obstacle] [--steps N] [--batch N]
//               [--lr F] [--lambda F] [--polish N] [--sim-steps N] [--sample-every N]
//               [--latent-grid N] [--latent-dim K] [--latent-frames N] [--latent-steps N]
//               [--in model.cynfs] [--out model.cynfs]

#include "cynfs/train/trainer.hpp"
#include "cynfs/version.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace cynfs;

namespace {

void usage() {
    std::printf(
        "cynfs-train %s - CyNFS model trainer (CyNNL 0.4.0)\n"
        "  --backend auto|gpu|cpu        training backend of the pressure predictor (default auto)\n"
        "  --mode pressure|latent|both   models to train (default pressure)\n"
        "  --preset tiny|balanced        pressure MLP: 2x16 or 2x32 (default balanced)\n"
        "  --grid N                      simulation grid N^3 (default 32)\n"
        "  --scenes a,b                  plume, obstacle, plume-obstacle (default all three)\n"
        "  --sim-steps N                 simulated steps per scene (default 64)\n"
        "  --sample-every N              keep one projection problem every N steps (default 4)\n"
        "  --steps N                     pressure training steps (default 600)\n"
        "  --batch N                     cells per training step (default 16384)\n"
        "  --lr F                        learning rate (default 2e-3)\n"
        "  --lambda F                    divergence loss weight lambda_div (default 0.05)\n"
        "  --polish N                    default Jacobi polish sweeps stored in the model (default 4)\n"
        "  --latent-grid N               latent PCA grid N^3 (default 16)\n"
        "  --latent-dim K                latent size (default 32, max 56)\n"
        "  --latent-frames N             frames per scene for the latent model (default 120)\n"
        "  --latent-steps N              stepper training steps (default 3000)\n"
        "  --in FILE                     continue from an existing .cynfs\n"
        "  --out FILE                    output .cynfs (default cynfs_model.cynfs)\n",
        CYNFS_VERSION_STRING);
}

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep)) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

bool parseScene(const std::string& n, ScenePreset& p) {
    if (n == "plume") p = ScenePreset::RisingPlume;
    else if (n == "obstacle") p = ScenePreset::MovingObstacle;
    else if (n == "plume-obstacle") p = ScenePreset::PlumeAroundObstacle;
    else return false;
    return true;
}

} // namespace

int main(int argc, char** argv) {
    train::Backend backend = train::Backend::Auto;
    std::string mode = "pressure";
    NeuralPreset preset = NeuralPreset::Balanced;
    uint32_t grid = 32, simSteps = 64, sampleEvery = 4, steps = 600, batch = 16384, polish = 4;
    uint32_t latentGrid = 16, latentDim = 32, latentFrames = 120, latentSteps = 3000;
    float lr = 2e-3f, lambda = 0.05f;
    std::vector<ScenePreset> scenes{ScenePreset::RisingPlume, ScenePreset::MovingObstacle,
                                    ScenePreset::PlumeAroundObstacle};
    std::string in, out = "cynfs_model.cynfs";

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else if (a == "--backend") {
            const std::string v = next();
            if (v == "auto") backend = train::Backend::Auto;
            else if (v == "gpu") backend = train::Backend::Gpu;
            else if (v == "cpu") backend = train::Backend::Cpu;
            else { std::fprintf(stderr, "bad --backend\n"); return 2; }
        } else if (a == "--mode") {
            mode = next();
            if (mode != "pressure" && mode != "latent" && mode != "both") { std::fprintf(stderr, "bad --mode\n"); return 2; }
        } else if (a == "--preset") {
            const std::string v = next();
            if (v == "tiny") preset = NeuralPreset::Tiny;
            else if (v == "balanced") preset = NeuralPreset::Balanced;
            else { std::fprintf(stderr, "bad --preset\n"); return 2; }
        } else if (a == "--grid") grid = uint32_t(std::stoul(next()));
        else if (a == "--scenes") {
            scenes.clear();
            for (const auto& n : split(next(), ',')) {
                ScenePreset p{};
                if (!parseScene(n, p)) { std::fprintf(stderr, "unknown scene %s\n", n.c_str()); return 2; }
                scenes.push_back(p);
            }
        } else if (a == "--sim-steps") simSteps = uint32_t(std::stoul(next()));
        else if (a == "--sample-every") sampleEvery = uint32_t(std::stoul(next()));
        else if (a == "--steps") steps = uint32_t(std::stoul(next()));
        else if (a == "--batch") batch = uint32_t(std::stoul(next()));
        else if (a == "--lr") lr = std::stof(next());
        else if (a == "--lambda") lambda = std::stof(next());
        else if (a == "--polish") polish = uint32_t(std::stoul(next()));
        else if (a == "--latent-grid") latentGrid = uint32_t(std::stoul(next()));
        else if (a == "--latent-dim") latentDim = uint32_t(std::stoul(next()));
        else if (a == "--latent-frames") latentFrames = uint32_t(std::stoul(next()));
        else if (a == "--latent-steps") latentSteps = uint32_t(std::stoul(next()));
        else if (a == "--in") in = next();
        else if (a == "--out") out = next();
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            usage();
            return 2;
        }
    }

    auto log = [](const std::string& s) { std::cout << s << '\n' << std::flush; };
    NfsModel model{};
    if (!in.empty()) {
        auto m = loadModel(in);
        if (!m.ok()) {
            std::fprintf(stderr, "cannot load %s: %s\n", in.c_str(), m.status().message.c_str());
            return 1;
        }
        model = std::move(m.value());
    }

    std::vector<SceneParams> sceneParams;
    for (size_t i = 0; i < scenes.size(); ++i) {
        SceneParams p{};
        p.preset = scenes[i];
        p.windX = (i % 2u) ? 0.15f : -0.1f;
        sceneParams.push_back(p);
    }

    if (mode == "pressure" || mode == "both") {
        train::DatasetOptions d{};
        d.dims = {grid, grid, grid};
        d.scenes = sceneParams;
        d.steps = simSteps;
        d.sampleEvery = sampleEvery;
        log("== dataset: " + std::to_string(grid) + "^3, " + std::to_string(scenes.size()) + " scene(s)");
        auto data = train::generatePressureDataset(d, log);
        if (!data.ok()) {
            std::fprintf(stderr, "dataset: %s\n", data.status().message.c_str());
            return 1;
        }
        log("   " + std::to_string(data.value().samples.size()) + " projection problems");
        train::PressureTrainOptions t{};
        t.preset = preset;
        t.steps = steps;
        t.batchSize = batch;
        t.learningRate = lr;
        t.loss.divergenceWeight = lambda;
        t.polishIterations = polish;
        t.backend = backend;
        log(std::string("== training pressure predictor (") + neuralPresetName(preset) + ", backend " +
            train::backendName(backend) + ")");
        auto rep = train::trainPressureModel(data.value(), t, model, log);
        if (!rep.ok()) {
            std::fprintf(stderr, "training: %s\n", rep.status().message.c_str());
            return 1;
        }
        std::printf("   backend %s, %u steps in %.1f s, loss %.4g -> %.4g (L2 %.4g, div %.4g), K = %.4g\n",
                    rep.value().backend.c_str(), rep.value().steps, rep.value().seconds, rep.value().first.total,
                    rep.value().last.total, rep.value().last.l2, rep.value().last.divergence,
                    double(model.pressure.outputScale));
        const auto ev = train::evaluatePressureModel(data.value(), model, polish, 60, defaultSimParams(scenes[0]).jacobiOmega);
        std::printf("   relative residual ||Ap+d||/||d||: neural %.4f | neural+%u polish %.4f | jacobi %u %.4f | jacobi 60 %.4f\n",
                    ev.neuralOnlyResidual, polish, ev.neuralResidual, polish, ev.jacobiSameResidual, ev.jacobiRefResidual);
    }
    if (mode == "latent" || mode == "both") {
        train::LatentDatasetOptions d{};
        d.latentDims = {latentGrid, latentGrid, latentGrid};
        d.scenes = sceneParams;
        d.frames = latentFrames;
        train::LatentTrainOptions t{};
        t.latentDim = latentDim;
        t.steps = latentSteps;
        log("== training latent model (" + std::to_string(latentGrid) + "^3, K = " + std::to_string(latentDim) + ")");
        auto rep = train::trainLatentModel(d, t, model, log);
        if (!rep.ok()) {
            std::fprintf(stderr, "latent training: %s\n", rep.status().message.c_str());
            return 1;
        }
        std::printf("   %u snapshots, K = %u, PCA error %.4f, rollout error %.4f, loss %.4g -> %.4g\n",
                    rep.value().snapshots, rep.value().latentDim, rep.value().pcaReconstructionError,
                    rep.value().rolloutError, rep.value().train.first.total, rep.value().train.last.total);
    }
    if (auto st = saveModel(model, out); !st.ok()) {
        std::fprintf(stderr, "save: %s\n", st.message.c_str());
        return 1;
    }
    log("== wrote " + out);
    return 0;
}
