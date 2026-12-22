// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT

#include "cynfs/core/format.hpp"

#include "cynnl/core/serializer.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <string>

namespace cynfs {

namespace {

constexpr char kMagic[8] = {'C', 'Y', 'N', 'F', 'S', '\0', '\r', '\n'};
constexpr uint32_t kHeaderSize = 64u;
constexpr uint64_t kAlign = 64u;
constexpr uint64_t kMaxFileSize = 4ull << 30;

struct FileHeader {
    char magic[8];
    uint32_t formatVersion;
    uint32_t flags;
    uint32_t sectionCount;
    uint32_t headerSize;
    uint64_t totalFileSize;
    uint32_t payloadCrc32;
    uint32_t headerCrc32;
    uint8_t reserved[24];
};
static_assert(sizeof(FileHeader) == 64);

struct SectionEntry {
    char tag[4];
    uint32_t flags;
    uint64_t offset;
    uint64_t byteSize;
    uint32_t crc32;
    uint32_t reserved;
};
static_assert(sizeof(SectionEntry) == 32);

struct PressureInfoBlob {
    uint32_t pyramidLevels;
    uint32_t preset;
    float outputScale;
    uint32_t polish;
    float divergenceWeight;
    uint32_t nx, ny, nz;
    uint32_t reserved[8];
};
static_assert(sizeof(PressureInfoBlob) == 64);

struct LatentInfoBlob {
    uint32_t nx, ny, nz;
    uint32_t latentDim;
    float densityScale;
    float velocityScale;
    float clampMargin;
    float transitionDt; // 0 in the files of CyNFS 0.1
    uint64_t stateSize;
    uint32_t reserved[6];
};
static_assert(sizeof(LatentInfoBlob) == 64);

struct Section {
    char tag[4];
    std::vector<uint8_t> bytes;
};

template <typename T>
std::vector<uint8_t> podBytes(const T& v) {
    std::vector<uint8_t> b(sizeof(T));
    std::memcpy(b.data(), &v, sizeof(T));
    return b;
}

std::vector<uint8_t> floatBytes(std::span<const float> v) {
    std::vector<uint8_t> b(v.size_bytes());
    if (!v.empty()) std::memcpy(b.data(), v.data(), v.size_bytes());
    return b;
}

Section makeSection(const char* tag, std::vector<uint8_t> bytes) {
    Section s{};
    std::memcpy(s.tag, tag, 4);
    s.bytes = std::move(bytes);
    return s;
}

Status err(StatusCode c, const std::string& m) { return Status::error(c, ".cynfs: " + m); }

} // namespace

cynnl::NetworkConfig makePressureNetworkConfig(NeuralPreset preset, uint32_t levels, uint64_t seed, float lr) {
    cynnl::NetworkConfig c{};
    c.encoding = cynnl::EncodingConfig::makeIdentity(featureCount(levels));
    c.mlp.hiddenWidth = neuralPresetWidth(preset);
    c.mlp.hiddenLayers = 2;
    c.mlp.outputDim = 1;
    c.mlp.hiddenActivation = cynnl::Activation::ReLU;
    c.mlp.outputActivation = cynnl::Activation::None;
    c.loss = cynnl::LossType::External;
    c.optimizer.type = cynnl::OptimizerType::Adam;
    c.optimizer.learningRate = lr;
    c.optimizer.encodingLearningRate = lr;
    c.optimizer.beta1 = 0.9f;
    c.optimizer.beta2 = 0.99f;
    c.optimizer.epsilon = 1e-10f;
    c.optimizer.weightDecay = 0.0f;
    c.ema.enabled = true;
    c.ema.decay = 0.98f;
    c.ema.biasCorrectedWarmup = true;
    c.seed = seed;
    return c;
}

cynnl::NetworkConfig makeLatentStepperConfig(uint32_t latentDim, uint32_t hiddenWidth, uint64_t seed, float lr) {
    cynnl::NetworkConfig c{};
    c.encoding = cynnl::EncodingConfig::makeIdentity(latentDim + kLatentControlDim);
    c.mlp.hiddenWidth = hiddenWidth;
    c.mlp.hiddenLayers = 2;
    c.mlp.outputDim = latentDim;
    c.mlp.hiddenActivation = cynnl::Activation::ReLU;
    c.mlp.outputActivation = cynnl::Activation::None;
    c.mlp.outputLayerInitScale = 0.1f;
    c.loss = cynnl::LossType::L2;
    c.optimizer.type = cynnl::OptimizerType::Adam;
    c.optimizer.learningRate = lr;
    c.optimizer.encodingLearningRate = lr;
    c.optimizer.epsilon = 1e-10f;
    c.optimizer.weightDecay = 0.0f;
    c.ema.enabled = true;
    c.ema.decay = 0.99f;
    c.seed = seed;
    return c;
}

Status validateModel(const NfsModel& m) {
    const auto bad = [](const char* what) { return Status::error(StatusCode::InvalidArgument, what); };
    if (m.hasPressure) {
        const PressureModelInfo& p = m.pressure;
        if (p.pyramidLevels == 0u || p.pyramidLevels > kMaxPyramidLevels) return bad("pressure model: bad pyramid levels");
        if (!std::isfinite(p.outputScale) || p.outputScale <= 0.0f) return bad("pressure model: bad output scale");
        if (m.pressureNet.inputDim() != featureCount(p.pyramidLevels) || m.pressureNet.outputDim() != 1u) {
            return bad("pressure model: the network does not match the pyramid levels");
        }
    }
    if (m.hasLatent) {
        if (auto st = validateLatent(m.latent, m.basis); !st.ok()) return st;
        if (m.stepper.inputDim() != m.basis.latentDim + kLatentControlDim || m.stepper.outputDim() != m.basis.latentDim) {
            return bad("latent model: the stepper does not match the basis");
        }
    }
    return Status::success();
}

Result<std::vector<uint8_t>> serializeModel(const NfsModel& m) {
    if (auto st = validateModel(m); !st.ok()) return err(st.code, st.message);
    std::vector<Section> sections;
    uint32_t flags = 0;
    if (m.hasPressure) {
        flags |= 1u;
        PressureInfoBlob pi{};
        pi.pyramidLevels = m.pressure.pyramidLevels;
        pi.preset = static_cast<uint32_t>(m.pressure.preset);
        pi.outputScale = m.pressure.outputScale;
        pi.polish = m.pressure.defaultPolishIterations;
        pi.divergenceWeight = m.pressure.divergenceWeight;
        pi.nx = m.pressure.trainedDims.nx;
        pi.ny = m.pressure.trainedDims.ny;
        pi.nz = m.pressure.trainedDims.nz;
        sections.push_back(makeSection("PINF", podBytes(pi)));
        auto net = cynnl::serializeNetwork(m.pressureNet, cynnl::SaveFlags::Default);
        if (!net.ok()) return net.status();
        sections.push_back(makeSection("PNET", std::move(net.value())));
    }
    if (m.hasLatent) {
        flags |= 2u;
        const LatentBasis& b = m.basis;
        LatentInfoBlob li{};
        li.nx = m.latent.latentDims.nx;
        li.ny = m.latent.latentDims.ny;
        li.nz = m.latent.latentDims.nz;
        li.latentDim = b.latentDim;
        li.densityScale = m.latent.densityScale;
        li.velocityScale = m.latent.velocityScale;
        li.clampMargin = m.latent.clampMargin;
        li.transitionDt = m.latent.transitionDt;
        li.stateSize = b.stateSize;
        sections.push_back(makeSection("LINF", podBytes(li)));
        sections.push_back(makeSection("LMEA", floatBytes(b.mean)));
        sections.push_back(makeSection("LBAS", floatBytes(b.basis)));
        std::vector<float> stats;
        stats.reserve(5u * b.latentDim);
        for (const auto* v : {&b.eigenvalues, &b.zMin, &b.zMax, &b.zStd, &b.dStd}) {
            stats.insert(stats.end(), v->begin(), v->end());
        }
        sections.push_back(makeSection("LSTA", floatBytes(stats)));
        auto net = cynnl::serializeNetwork(m.stepper, cynnl::SaveFlags::Default);
        if (!net.ok()) return net.status();
        sections.push_back(makeSection("LNET", std::move(net.value())));
    }
    if (sections.empty()) return err(StatusCode::InvalidArgument, "model has neither a pressure nor a latent part");

    const uint64_t tableBytes = sizeof(SectionEntry) * sections.size();
    uint64_t offset = cynnl::alignUp64(kHeaderSize + tableBytes, kAlign);
    std::vector<SectionEntry> table(sections.size());
    for (size_t i = 0; i < sections.size(); ++i) {
        SectionEntry& e = table[i];
        std::memcpy(e.tag, sections[i].tag, 4);
        e.flags = 0;
        e.offset = offset;
        e.byteSize = sections[i].bytes.size();
        e.crc32 = cynnl::crc32(sections[i].bytes);
        e.reserved = 0;
        offset = cynnl::alignUp64(offset + e.byteSize, kAlign);
    }
    std::vector<uint8_t> out(offset, 0u);
    std::memcpy(out.data() + kHeaderSize, table.data(), tableBytes);
    for (size_t i = 0; i < sections.size(); ++i) {
        if (!sections[i].bytes.empty()) {
            std::memcpy(out.data() + table[i].offset, sections[i].bytes.data(), sections[i].bytes.size());
        }
    }
    FileHeader h{};
    std::memcpy(h.magic, kMagic, 8);
    h.formatVersion = kCynfsFormatVersion;
    h.flags = flags;
    h.sectionCount = static_cast<uint32_t>(sections.size());
    h.headerSize = kHeaderSize;
    h.totalFileSize = out.size();
    h.payloadCrc32 = cynnl::crc32(std::span<const uint8_t>(out).subspan(kHeaderSize));
    std::memcpy(out.data(), &h, sizeof(h));
    h.headerCrc32 = cynnl::crc32(std::span<const uint8_t>(out).subspan(0, 36));
    std::memcpy(out.data(), &h, sizeof(h));
    return out;
}

Result<NfsModel> deserializeModel(std::span<const uint8_t> bytes) {
    if (bytes.size() < kHeaderSize) return err(StatusCode::InvalidFormat, "file too small");
    FileHeader h{};
    std::memcpy(&h, bytes.data(), sizeof(h));
    if (std::memcmp(h.magic, kMagic, 8) != 0) return err(StatusCode::InvalidFormat, "bad magic");
    if (cynnl::crc32(bytes.subspan(0, 36)) != h.headerCrc32) return err(StatusCode::ChecksumMismatch, "header CRC32 mismatch");
    if (h.formatVersion != kCynfsFormatVersion) return err(StatusCode::Unsupported, "unsupported format version");
    if (h.headerSize != kHeaderSize || h.totalFileSize != bytes.size() || h.totalFileSize > kMaxFileSize) {
        return err(StatusCode::InvalidFormat, "bad header size / file size");
    }
    if (cynnl::crc32(bytes.subspan(kHeaderSize)) != h.payloadCrc32) {
        return err(StatusCode::ChecksumMismatch, "payload CRC32 mismatch");
    }
    if (h.sectionCount == 0u || h.sectionCount > 64u ||
        kHeaderSize + uint64_t(h.sectionCount) * sizeof(SectionEntry) > bytes.size()) {
        return err(StatusCode::InvalidFormat, "bad section table");
    }
    std::vector<SectionEntry> table(h.sectionCount);
    std::memcpy(table.data(), bytes.data() + kHeaderSize, table.size() * sizeof(SectionEntry));
    auto find = [&](const char* tag) -> Result<std::span<const uint8_t>> {
        for (const SectionEntry& e : table) {
            if (std::memcmp(e.tag, tag, 4) != 0) continue;
            if (e.offset % kAlign != 0u || e.offset > bytes.size() || e.byteSize > bytes.size() - e.offset) {
                return err(StatusCode::InvalidFormat, std::string("section out of bounds: ") + tag);
            }
            auto s = bytes.subspan(e.offset, e.byteSize);
            if (cynnl::crc32(s) != e.crc32) return err(StatusCode::ChecksumMismatch, std::string("section CRC32 mismatch: ") + tag);
            return s;
        }
        return err(StatusCode::InvalidFormat, std::string("missing section ") + tag);
    };
    NfsModel m{};
    if (h.flags & 1u) {
        auto pi = find("PINF");
        if (!pi.ok()) return pi.status();
        if (pi.value().size() != sizeof(PressureInfoBlob)) return err(StatusCode::InvalidFormat, "bad PINF size");
        PressureInfoBlob b{};
        std::memcpy(&b, pi.value().data(), sizeof(b));
        if (b.pyramidLevels == 0u || b.pyramidLevels > kMaxPyramidLevels || b.preset > 1u) {
            return err(StatusCode::InvalidFormat, "bad pressure model info");
        }
        m.pressure.pyramidLevels = b.pyramidLevels;
        m.pressure.preset = static_cast<NeuralPreset>(b.preset);
        m.pressure.outputScale = b.outputScale;
        m.pressure.defaultPolishIterations = b.polish;
        m.pressure.divergenceWeight = b.divergenceWeight;
        m.pressure.trainedDims = {b.nx, b.ny, b.nz};
        auto pn = find("PNET");
        if (!pn.ok()) return pn.status();
        auto net = cynnl::deserializeNetwork(pn.value());
        if (!net.ok()) return net.status();
        m.pressureNet = std::move(net.value());
        m.hasPressure = true;
    }
    if (h.flags & 2u) {
        auto li = find("LINF");
        if (!li.ok()) return li.status();
        if (li.value().size() != sizeof(LatentInfoBlob)) return err(StatusCode::InvalidFormat, "bad LINF size");
        LatentInfoBlob b{};
        std::memcpy(&b, li.value().data(), sizeof(b));
        const GridDims ld{b.nx, b.ny, b.nz};
        if (!validateDims(ld).ok() || b.latentDim == 0u || b.latentDim > kMaxLatentDim ||
            b.stateSize != ld.cellCount() * kLatentChannels) {
            return err(StatusCode::InvalidFormat, "bad latent model info");
        }
        m.latent.latentDims = ld;
        m.latent.latentDim = b.latentDim;
        m.latent.densityScale = b.densityScale;
        m.latent.velocityScale = b.velocityScale;
        m.latent.clampMargin = b.clampMargin;
        m.latent.transitionDt = b.transitionDt;
        LatentBasis& lb = m.basis;
        lb.latentDim = b.latentDim;
        lb.stateSize = b.stateSize;
        auto readFloats = [&](const char* tag, size_t count, std::vector<float>& dst) -> Status {
            auto s = find(tag);
            if (!s.ok()) return s.status();
            if (s.value().size() != count * sizeof(float)) return err(StatusCode::InvalidFormat, std::string("bad size of ") + tag);
            dst.resize(count);
            std::memcpy(dst.data(), s.value().data(), s.value().size());
            return Status::success();
        };
        if (auto st = readFloats("LMEA", b.stateSize, lb.mean); !st.ok()) return st;
        if (auto st = readFloats("LBAS", size_t(b.latentDim) * b.stateSize, lb.basis); !st.ok()) return st;
        std::vector<float> stats;
        if (auto st = readFloats("LSTA", size_t(5) * b.latentDim, stats); !st.ok()) return st;
        const auto K = static_cast<std::ptrdiff_t>(b.latentDim);
        lb.eigenvalues.assign(stats.begin(), stats.begin() + K);
        lb.zMin.assign(stats.begin() + K, stats.begin() + 2 * K);
        lb.zMax.assign(stats.begin() + 2 * K, stats.begin() + 3 * K);
        lb.zStd.assign(stats.begin() + 3 * K, stats.begin() + 4 * K);
        lb.dStd.assign(stats.begin() + 4 * K, stats.begin() + 5 * K);
        auto ln = find("LNET");
        if (!ln.ok()) return ln.status();
        auto net = cynnl::deserializeNetwork(ln.value());
        if (!net.ok()) return net.status();
        m.stepper = std::move(net.value());
        m.hasLatent = true;
    }
    if (!m.hasPressure && !m.hasLatent) return err(StatusCode::InvalidFormat, "no model in file");
    if (auto st = validateModel(m); !st.ok()) return err(StatusCode::InvalidFormat, st.message);
    return m;
}

Status saveModel(const NfsModel& model, const std::filesystem::path& path) {
    auto bytes = serializeModel(model);
    if (!bytes.ok()) return bytes.status();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return err(StatusCode::IoError, "cannot open " + path.string());
    f.write(reinterpret_cast<const char*>(bytes.value().data()), static_cast<std::streamsize>(bytes.value().size()));
    if (!f) return err(StatusCode::IoError, "write failed: " + path.string());
    return Status::success();
}

Result<NfsModel> loadModel(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return err(StatusCode::IoError, "cannot open " + path.string());
    const auto size = static_cast<uint64_t>(f.tellg());
    if (size > kMaxFileSize) return err(StatusCode::InvalidFormat, "file too large");
    std::vector<uint8_t> bytes(size);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
    if (!f) return err(StatusCode::IoError, "read failed: " + path.string());
    return deserializeModel(bytes);
}

} // namespace cynfs
