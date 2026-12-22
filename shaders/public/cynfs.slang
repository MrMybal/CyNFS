// Copyright (c) 2026 CyNFS Contributors
// SPDX-License-Identifier: MIT
//
// Public Slang module of CyNFS (Cy Neural Fluid Simulation).
//   import cynnl;
//   import cynfs;
// Compiled with: -profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name
//
// Every function mirrors the C++ reference of src/core (grid.cpp, solver.cpp, pyramid.cpp) formula
// for formula, so the GPU pipeline matches CpuNfsSession up to float rounding.
//
// Layout conventions (MAC grid, x fastest):
//   cells  nx * ny * nz           index x + nx (y + ny z), centre at (x + 0.5, y + 0.5, z + 0.5)
//   U      (nx + 1) * ny * nz     face (x, y + 0.5, z + 0.5)
//   V      nx * (ny + 1) * nz     face (x + 0.5, y, z + 0.5)
//   W      nx * ny * (nz + 1)     face (x + 0.5, y + 0.5, z)
// Domain faces: 0 -X, 1 +X, 2 -Y, 3 +Y, 4 -Z, 5 +Z. Pressure is kinematic and dt-scaled: u = u* - grad p.

module cynfs;

import cynnl;

public static const uint CYNFS_MAX_OBSTACLES = 8u;
public static const uint CYNFS_MAX_SOURCES = 8u;
public static const uint CYNFS_USER_SOLID = 255u;
public static const uint CYNFS_MAX_LEVELS = 6u;
public static const uint CYNFS_GROUP_SIZE = 64u;

public static const uint CYNFS_FLAG_USER_MASK = 1u;
public static const uint CYNFS_FLAG_CONFINEMENT = 2u;

public static const uint CYNFS_SHAPE_SPHERE = 0u;
public static const uint CYNFS_SHAPE_CYLINDER_Z = 1u;
public static const uint CYNFS_SHAPE_BOX = 2u;

// Mirrors cynfs::vk::GpuGrid (192 bytes, scalar layout).
public struct CynfsGrid {
    public uint nx, ny, nz, cellCount;
    public uint openMask, inflowMask, obstacleCount, sourceCount;
    public float inflowX, inflowY, inflowZ, dt;
    public float buoyancyDensity, buoyancyTemperature, ambientTemperature, vorticityEpsilon;
    public float decayVelocity, decayDensity, decayTemperature, jacobiOmega;
    public uint levels, flags, pad0, pad1;
    public uint4 levelDims[6]; // (nx, ny, nz, offset) of each divergence pyramid level
};

// Mirrors cynfs::ObstacleDesc (48 bytes).
public struct CynfsObstacle {
    public uint shape;
    public float cx, cy, cz;
    public float sx, sy, sz;
    public float vx, vy, vz;
    public uint pad0, pad1;
};

// Mirrors cynfs::SourceDesc (48 bytes).
public struct CynfsSource {
    public float cx, cy, cz, radius;
    public float density, temperature;
    public float vx, vy, vz;
    public uint enabled, pad0, pad1;
};

// ---------------------------------------------------------------------------------------------
// Indexing
// ---------------------------------------------------------------------------------------------
public uint cynfsCell(CynfsGrid g, uint x, uint y, uint z) { return x + g.nx * (y + g.ny * z); }
public uint cynfsUIndex(CynfsGrid g, uint x, uint y, uint z) { return x + (g.nx + 1u) * (y + g.ny * z); }
public uint cynfsVIndex(CynfsGrid g, uint x, uint y, uint z) { return x + g.nx * (y + (g.ny + 1u) * z); }
public uint cynfsWIndex(CynfsGrid g, uint x, uint y, uint z) { return x + g.nx * (y + g.ny * z); }

// Sizes of field `which` (0 U, 1 V, 2 W, 3 cells).
public uint3 cynfsFieldSize(CynfsGrid g, uint which) {
    if (which == 0u) return uint3(g.nx + 1u, g.ny, g.nz);
    if (which == 1u) return uint3(g.nx, g.ny + 1u, g.nz);
    if (which == 2u) return uint3(g.nx, g.ny, g.nz + 1u);
    return uint3(g.nx, g.ny, g.nz);
}
// Position (in cells) of element (0, 0, 0) of field `which`.
public float3 cynfsFieldOrigin(uint which) {
    if (which == 0u) return float3(0.0, 0.5, 0.5);
    if (which == 1u) return float3(0.5, 0.0, 0.5);
    if (which == 2u) return float3(0.5, 0.5, 0.0);
    return float3(0.5, 0.5, 0.5);
}
public uint3 cynfsUnflatten(uint i, uint3 size) {
    uint x = i % size.x;
    uint t = i / size.x;
    return uint3(x, t % size.y, t / size.y);
}

// ---------------------------------------------------------------------------------------------
// Trilinear sampling (cynfs::trilinearSample): sample i of an axis sits at coordinate i, clamped.
// ---------------------------------------------------------------------------------------------
float cynfsLerp(float a, float b, float t) { return a + (b - a) * t; }

// Grid coordinate clamped to [0, size - 1], 0 for NaN (cynfs::clampGridCoord). The indices are
// bounded again as integers: without shaderSignedZeroInfNanPreserve a driver may ignore NaN.
float cynfsClampGridCoord(float g, uint size) { return g > 0.0 ? min(g, float(size - 1u)) : 0.0; }

public float cynfsTrilinear(RWStructuredBuffer<float> a, uint base, uint3 size, float3 g, uint stride = 1u,
                            uint channel = 0u) {
    float gx = cynfsClampGridCoord(g.x, size.x);
    float gy = cynfsClampGridCoord(g.y, size.y);
    float gz = cynfsClampGridCoord(g.z, size.z);
    uint x0 = min(uint(gx), size.x - 1u), y0 = min(uint(gy), size.y - 1u), z0 = min(uint(gz), size.z - 1u);
    uint x1 = min(x0 + 1u, size.x - 1u), y1 = min(y0 + 1u, size.y - 1u), z1 = min(z0 + 1u, size.z - 1u);
    float tx = gx - float(x0), ty = gy - float(y0), tz = gz - float(z0);
    uint sxy = size.x * size.y;
    float c000 = a[base + stride * (x0 + size.x * y0 + sxy * z0) + channel];
    float c100 = a[base + stride * (x1 + size.x * y0 + sxy * z0) + channel];
    float c010 = a[base + stride * (x0 + size.x * y1 + sxy * z0) + channel];
    float c110 = a[base + stride * (x1 + size.x * y1 + sxy * z0) + channel];
    float c001 = a[base + stride * (x0 + size.x * y0 + sxy * z1) + channel];
    float c101 = a[base + stride * (x1 + size.x * y0 + sxy * z1) + channel];
    float c011 = a[base + stride * (x0 + size.x * y1 + sxy * z1) + channel];
    float c111 = a[base + stride * (x1 + size.x * y1 + sxy * z1) + channel];
    float c00 = cynfsLerp(c000, c100, tx);
    float c10 = cynfsLerp(c010, c110, tx);
    float c01 = cynfsLerp(c001, c101, tx);
    float c11 = cynfsLerp(c011, c111, tx);
    return cynfsLerp(cynfsLerp(c00, c10, ty), cynfsLerp(c01, c11, ty), tz);
}

// x: cynfsTrilinear of an array of `size`; y, z: min / max of the 8 samples it reads (MacCormack limiter).
public float3 cynfsTrilinearRange(RWStructuredBuffer<float> a, uint3 size, float3 g) {
    float gx = cynfsClampGridCoord(g.x, size.x);
    float gy = cynfsClampGridCoord(g.y, size.y);
    float gz = cynfsClampGridCoord(g.z, size.z);
    uint x0 = min(uint(gx), size.x - 1u), y0 = min(uint(gy), size.y - 1u), z0 = min(uint(gz), size.z - 1u);
    uint x1 = min(x0 + 1u, size.x - 1u), y1 = min(y0 + 1u, size.y - 1u), z1 = min(z0 + 1u, size.z - 1u);
    float tx = gx - float(x0), ty = gy - float(y0), tz = gz - float(z0);
    float v[8];
    float mn = 3.0e38, mx = -3.0e38;
    [ForceUnroll]
    for (uint k = 0u; k < 8u; ++k) {
        uint xx = (k & 1u) != 0u ? x1 : x0;
        uint yy = ((k >> 1u) & 1u) != 0u ? y1 : y0;
        uint zz = (k >> 2u) != 0u ? z1 : z0;
        v[k] = a[xx + size.x * (yy + size.y * zz)];
        mn = min(mn, v[k]);
        mx = max(mx, v[k]);
    }
    float c00 = cynfsLerp(v[0], v[1], tx);
    float c10 = cynfsLerp(v[2], v[3], tx);
    float c01 = cynfsLerp(v[4], v[5], tx);
    float c11 = cynfsLerp(v[6], v[7], tx);
    return float3(cynfsLerp(cynfsLerp(c00, c10, ty), cynfsLerp(c01, c11, ty), tz), mn, mx);
}

// Min / max of the 8 samples cynfsTrilinear reads.
public float2 cynfsCornerMinMax(RWStructuredBuffer<float> a, uint3 size, float3 g) {
    return cynfsTrilinearRange(a, size, g).yz;
}

public float3 cynfsSampleVelocity(CynfsGrid g, RWStructuredBuffer<float> u, RWStructuredBuffer<float> v,
                                  RWStructuredBuffer<float> w, float3 p) {
    return float3(cynfsTrilinear(u, 0u, cynfsFieldSize(g, 0u), float3(p.x, p.y - 0.5, p.z - 0.5)),
                  cynfsTrilinear(v, 0u, cynfsFieldSize(g, 1u), float3(p.x - 0.5, p.y, p.z - 0.5)),
                  cynfsTrilinear(w, 0u, cynfsFieldSize(g, 2u), float3(p.x - 0.5, p.y - 0.5, p.z)));
}

// RK2 (midpoint) backtrace of position p over dt.
public float3 cynfsBacktrace(CynfsGrid g, RWStructuredBuffer<float> u, RWStructuredBuffer<float> v,
                             RWStructuredBuffer<float> w, float3 p, float dt) {
    float3 v1 = cynfsSampleVelocity(g, u, v, w, p);
    float3 m = float3(p.x - 0.5 * dt * v1.x, p.y - 0.5 * dt * v1.y, p.z - 0.5 * dt * v1.z);
    float3 v2 = cynfsSampleVelocity(g, u, v, w, m);
    return float3(p.x - dt * v2.x, p.y - dt * v2.y, p.z - dt * v2.z);
}

// ---------------------------------------------------------------------------------------------
// Obstacles, sources and boundary conditions
// ---------------------------------------------------------------------------------------------
public bool cynfsPointInObstacle(CynfsObstacle o, float3 p) {
    float dx = p.x - o.cx, dy = p.y - o.cy, dz = p.z - o.cz;
    if (o.shape == CYNFS_SHAPE_SPHERE) return dx * dx + dy * dy + dz * dz <= o.sx * o.sx;
    if (o.shape == CYNFS_SHAPE_CYLINDER_Z) return dx * dx + dy * dy <= o.sx * o.sx;
    if (o.shape == CYNFS_SHAPE_BOX) return abs(dx) <= o.sx && abs(dy) <= o.sy && abs(dz) <= o.sz;
    return false;
}

public bool cynfsInsideSource(CynfsSource s, float3 p) {
    float dx = p.x - s.cx, dy = p.y - s.cy, dz = p.z - s.cz;
    return s.enabled != 0u && dx * dx + dy * dy + dz * dz <= s.radius * s.radius;
}

public float3 cynfsSolidVelocity(CynfsGrid g, StructuredBuffer<CynfsObstacle> obstacles, uint id) {
    if (id == 0u || id == CYNFS_USER_SOLID || id > g.obstacleCount) return float3(0.0, 0.0, 0.0);
    CynfsObstacle o = obstacles[id - 1u];
    return float3(o.vx, o.vy, o.vz);
}

float cynfsComponent(float3 v, uint c) { return c == 0u ? v.x : (c == 1u ? v.y : v.z); }

// Boundary value of face `component` between cells a (negative side) and b (positive side).
// Returns true when the face is prescribed (solid / wall / inflow); mirrors prescribedFace in grid.cpp.
public bool cynfsPrescribedFace(CynfsGrid g, StructuredBuffer<CynfsObstacle> obstacles, RWStructuredBuffer<uint> solid,
                                uint component, bool aInside, uint a, bool bInside, uint b, out float value) {
    value = 0.0;
    if (!aInside || !bInside) {
        uint faceIdx = component * 2u + (aInside ? 1u : 0u);
        uint inner = aInside ? a : b;
        bool open = ((g.openMask >> faceIdx) & 1u) != 0u;
        bool inflow = ((g.inflowMask >> faceIdx) & 1u) != 0u;
        if (!open && !inflow) {
            value = 0.0;
            return true;
        }
        if (inflow) {
            value = cynfsComponent(float3(g.inflowX, g.inflowY, g.inflowZ), component);
            return true;
        }
        uint id = solid[inner];
        if (id != 0u) {
            value = cynfsComponent(cynfsSolidVelocity(g, obstacles, id), component);
            return true;
        }
        return false;
    }
    uint ia = solid[a];
    uint ib = solid[b];
    if (ia == 0u && ib == 0u) return false;
    if (ia != 0u && ib != 0u) {
        value = 0.5 * (cynfsComponent(cynfsSolidVelocity(g, obstacles, ia), component) +
                       cynfsComponent(cynfsSolidVelocity(g, obstacles, ib), component));
    } else {
        value = cynfsComponent(cynfsSolidVelocity(g, obstacles, ia != 0u ? ia : ib), component);
    }
    return true;
}

// Poisson stencil packing (cynfs::CellStencil): bits 0..5 fluid neighbours (-x +x -y +y -z +z),
// bits 8..15 diagonal (fluid neighbours + open ghost cells). 0 = solid / inactive cell.
public uint cynfsStencilNeighbors(uint s) { return s & 63u; }
public uint cynfsStencilDiag(uint s) { return (s >> 8u) & 255u; }

public float cynfsNeighborSum(CynfsGrid g, RWStructuredBuffer<float> p, uint c, uint s) {
    float sum = 0.0;
    uint nb = s & 63u;
    uint sxy = g.nx * g.ny;
    if ((nb & 1u) != 0u) sum += p[c - 1u];
    if ((nb & 2u) != 0u) sum += p[c + 1u];
    if ((nb & 4u) != 0u) sum += p[c - g.nx];
    if ((nb & 8u) != 0u) sum += p[c + g.nx];
    if ((nb & 16u) != 0u) sum += p[c - sxy];
    if ((nb & 32u) != 0u) sum += p[c + sxy];
    return sum;
}

// (A p)[c] = diag p[c] - sum of fluid neighbours.
public float cynfsApplyPoisson(CynfsGrid g, RWStructuredBuffer<float> p, uint c, uint s) {
    uint dg = cynfsStencilDiag(s);
    if (dg == 0u) return 0.0;
    return float(dg) * p[c] - cynfsNeighborSum(g, p, c, s);
}

// ---------------------------------------------------------------------------------------------
// Neural pressure features (8 L + 4), mirrors computeCellFeatures in pyramid.cpp
// ---------------------------------------------------------------------------------------------
public uint cynfsFeatureCount(uint levels) { return 8u * levels + 4u; }

public float cynfsPyramidSample(CynfsGrid g, RWStructuredBuffer<float> pyr, uint level, float3 p) {
    uint4 ld = g.levelDims[level];
    return cynfsTrilinear(pyr, ld.w, ld.xyz, float3(p.x - 0.5, p.y - 0.5, p.z - 0.5));
}

public void cynfsBoundaryProximity(CynfsGrid g, uint x, uint y, uint z, out float4 prox) {
    float p[3] = { float(x) + 0.5, float(y) + 0.5, float(z) + 0.5 };
    float n[3] = { float(g.nx), float(g.ny), float(g.nz) };
    float dOpen = 1e6;
    float wall[3] = { 0.0, 0.0, 0.0 };
    [ForceUnroll]
    for (uint axis = 0u; axis < 3u; ++axis) {
        float dWall = 1e6;
        float dNeg = p[axis];
        float dPos = n[axis] - p[axis];
        if (((g.openMask >> (axis * 2u)) & 1u) != 0u) dOpen = min(dOpen, dNeg);
        else dWall = min(dWall, dNeg);
        if (((g.openMask >> (axis * 2u + 1u)) & 1u) != 0u) dOpen = min(dOpen, dPos);
        else dWall = min(dWall, dPos);
        wall[axis] = dWall / (dWall + 8.0);
    }
    prox = float4(dOpen / (dOpen + 16.0), wall[0], wall[1], wall[2]);
}

static const float3 kCynfsOffsets[7] = {
    float3(0.0, 0.0, 0.0), float3(-1.0, 0.0, 0.0), float3(1.0, 0.0, 0.0), float3(0.0, -1.0, 0.0),
    float3(0.0, 1.0, 0.0), float3(0.0, 0.0, -1.0), float3(0.0, 0.0, 1.0)
};

// Writes features [0, 8 L + 4) of cell (x, y, z) into f; the rest of f is left untouched.
public void cynfsCellFeatures(CynfsGrid g, RWStructuredBuffer<float> pyrDiv, RWStructuredBuffer<float> pyrSolid,
                              uint x, uint y, uint z, inout float f[CYNNL_MAX_HIDDEN]) {
    uint L = min(g.levels, CYNFS_MAX_LEVELS);
    uint k = 0u;
    for (uint l = 0u; l < L; ++l) {
        float inv = 1.0 / float(1u << l);
        float3 p = float3((float(x) + 0.5) * inv, (float(y) + 0.5) * inv, (float(z) + 0.5) * inv);
        [ForceUnroll]
        for (uint o = 0u; o < 7u; ++o) {
            f[k] = cynfsPyramidSample(g, pyrDiv, l, p + kCynfsOffsets[o]);
            ++k;
        }
    }
    for (uint l = 0u; l < L; ++l) {
        float inv = 1.0 / float(1u << l);
        float3 p = float3((float(x) + 0.5) * inv, (float(y) + 0.5) * inv, (float(z) + 0.5) * inv);
        f[k] = cynfsPyramidSample(g, pyrSolid, l, p);
        ++k;
    }
    float4 prox;
    cynfsBoundaryProximity(g, x, y, z, prox);
    f[k] = prox.x;
    f[k + 1u] = prox.y;
    f[k + 2u] = prox.z;
    f[k + 3u] = prox.w;
}

// Feature k of cell (x, y, z) alone (same values as cynfsCellFeatures, no local array): lets a
// batch kernel run one thread per (cell, feature) with coalesced writes.
public float cynfsCellFeature(CynfsGrid g, RWStructuredBuffer<float> pyrDiv, RWStructuredBuffer<float> pyrSolid,
                              uint x, uint y, uint z, uint k) {
    uint L = min(g.levels, CYNFS_MAX_LEVELS);
    float3 c = float3(float(x) + 0.5, float(y) + 0.5, float(z) + 0.5);
    if (k < 7u * L) {
        uint l = k / 7u;
        uint o = k - 7u * l;
        float3 p = c * (1.0 / float(1u << l));
        if (o > 0u) {
            uint axis = (o - 1u) >> 1u;
            float s = ((o - 1u) & 1u) != 0u ? 1.0 : -1.0;
            p[axis] += s;
        }
        return cynfsPyramidSample(g, pyrDiv, l, p);
    }
    if (k < 8u * L) {
        uint l = k - 7u * L;
        return cynfsPyramidSample(g, pyrSolid, l, c * (1.0 / float(1u << l)));
    }
    float4 prox;
    cynfsBoundaryProximity(g, x, y, z, prox);
    uint j = k - 8u * L;
    return j == 0u ? prox.x : (j == 1u ? prox.y : (j == 2u ? prox.z : prox.w));
}

// Batch cell of the training gather (cynfs::train::batchCell): PCG hash, bit-exact with the C++.
public uint cynfsBatchCell(uint seed, uint i, uint n) {
    return cynnlPcgHash(seed * 0x9E3779B9u + i) % n;
}
