#include "common/logger.h"
#include "engine/runtime.h"
#include "gpu/gpu_compute_pass.h"
#include "gpu/shader_source_provider.h"
#include "physics/physics_pass_definitions.h"
#include "physics/rigid_body_common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cressim::neo;
using namespace Diligent;
using namespace cressim::neo::physics;

namespace
{
void check(bool value, const char *message)
{
    if (!value) throw std::runtime_error(message);
}

template <size_t N>
bool dispatchBindings(gpu::GpuComputePass &pass, IDeviceContext *ctx,
                      const std::vector<gpu::GpuBufferBinding> &bindings)
{
    check(bindings.size() == N, "Unexpected shader resource count");
    std::array<gpu::GpuBufferBinding, N> fixed;
    std::copy(bindings.begin(), bindings.end(), fixed.begin());
    return pass.dispatch(ctx, 0, fixed, 1);
}

uint32_t cellKey(int x, int y, int z)
{
    return uint32_t(x) * 73856093u ^ uint32_t(y) * 19349663u ^ uint32_t(z) * 83492791u;
}
}

// Exercise the real shaders. Cached cell ranges must produce exactly the same
// ordered neighbors as fresh searches, including particles crossing the support
// distance, full lists, grid rebuilds, fixed particles and environment/mask filters.
int main()
{
    try
    {
        engine::Runtime runtime;
        engine::RuntimeConfig config{};
        config.gpuDeviceDesc.enableValidation = true;
        check(runtime.initialize(config), "Runtime initialization failed");
        auto &device = *runtime.getGpuDevice();
        gpu::GpuGraphicsBackendContext backend{};
        check(device.tryGetGraphicsBackendContext(backend), "Missing graphics context");
        auto *ctx = backend.graphicsContext;
        const auto mask = gpu::contextMaskForId(backend.contextId);
        std::map<std::string, RefCntAutoPtr<IBuffer>> buffers;
        auto make = [&](const char *name, const void *data, unsigned stride, unsigned count,
                        BIND_FLAGS flags = BIND_SHADER_RESOURCE | BIND_UNORDERED_ACCESS) {
            BufferDesc desc{};
            desc.Name = name;
            desc.Size = Uint64(stride) * count;
            desc.BindFlags = flags;
            desc.ImmediateContextMask = mask;
            if (flags != BIND_UNIFORM_BUFFER)
            {
                desc.Mode = BUFFER_MODE_STRUCTURED;
                desc.ElementByteStride = stride;
            }
            BufferData initial{};
            initial.pData = data;
            initial.DataSize = desc.Size;
            backend.renderDevice->CreateBuffer(desc, data ? &initial : nullptr, &buffers[name]);
            check(buffers[name] != nullptr, "Buffer allocation failed");
        };
        auto update = [&](const char *name, const auto &data) {
            ctx->UpdateBuffer(buffers.at(name), 0, sizeof(data), &data,
                              RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
        };
        auto read = [&](const char *name, auto &data) {
            BufferDesc desc{};
            desc.Name = "NeighborSearch.Readback";
            desc.Size = sizeof(data);
            desc.Usage = USAGE_STAGING;
            desc.CPUAccessFlags = CPU_ACCESS_READ;
            desc.ImmediateContextMask = mask;
            RefCntAutoPtr<IBuffer> staging;
            backend.renderDevice->CreateBuffer(desc, nullptr, &staging);
            check(staging != nullptr, "Readback allocation failed");
            ctx->CopyBuffer(buffers.at(name), 0, RESOURCE_STATE_TRANSITION_MODE_TRANSITION,
                            staging, 0, sizeof(data), RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
            ctx->Flush();
            ctx->WaitForIdle();
            void *mapped = nullptr;
            ctx->MapBuffer(staging, MAP_READ, MAP_FLAG_DO_NOT_WAIT, mapped);
            check(mapped != nullptr, "Readback mapping failed");
            std::memcpy(&data, mapped, sizeof(data));
            ctx->UnmapBuffer(staging, MAP_READ);
        };
        constexpr unsigned N = 8, K = 8;
        std::array<float4, N> positions{{{.1f, .1f, .1f, 1}, {.9f, .1f, .1f, 1},
            {1.15f, .1f, .1f, 1}, {-.7f, .1f, .1f, 1}, {.2f, .1f, .1f, 1},
            {.3f, .1f, .1f, 1}, {.4f, .1f, .1f, 1}, {.5f, .1f, .1f, 0}}};
        std::array<float4, N> deltas{};
        std::array<unsigned, N> kinds{1, 1, 1, 1, 0, 1, 0, 1};
        std::array<uint4, N> metadata;
        metadata.fill({0, 0x80000000u, 1, 1});
        metadata[5].x = 1; // A different environment must never enter the list.
        metadata[6].w = 0;
        std::array<unsigned, N> zeros{}, owners;
        owners.fill(0xffffffffu);
        owners[4] = 0;
        std::array<float, N> radii;
        radii.fill(1.0f);
        FluidMaterialGpu material{};
        material.smoothingRadius = 1;
        GpuFluidSurfaceBodyParams surface{};
        surface.collision.x = 1;
        GpuParticleDispatchConstants constants{};
        constants.particleCount = N;
        constants.particleGridCellSize = 1;
        constants.particleCellRangeCapacity = N;
        constants.maxFluidNeighborhood = K;
        constants.particleCandidatePairCapacity = N * K;
        make("PhysicsParticleDispatchConstantsBuffer", &constants, sizeof(constants), 1,
             BIND_UNIFORM_BUFFER);
        make("g_ParticlePositionsInvMass", positions.data(), sizeof(float4), N);
        make("g_FluidIterationDelta", deltas.data(), sizeof(float4), N);
        make("g_ParticleKinds", kinds.data(), sizeof(unsigned), N);
        make("g_ParticleBroadPhaseMetadata", metadata.data(), sizeof(uint4), N);
        make("g_FluidMaterialIndices", zeros.data(), sizeof(unsigned), N);
        make("g_FluidMaterials", &material, sizeof(material), 1);
        make("g_CandidateCounts", zeros.data(), sizeof(unsigned), N);
        make("g_CandidateOffsets", zeros.data(), sizeof(unsigned), N);
        make("g_FluidNeighborPairs", nullptr, sizeof(GpuParticleCandidatePair), N * K);
        make("g_ParticleCandidatePairs", nullptr, sizeof(GpuParticleCandidatePair), N * K);
        make("g_FluidNeighborCellRanges", nullptr, sizeof(uint2), N * 27);
        make("g_ParticleBroadPhaseEntries", nullptr, sizeof(GpuParticleBroadPhaseEntry), N);
        make("g_SortedParticleBroadPhaseKeys", nullptr, sizeof(GpuMortonCodeElement), N);
        make("g_ParticleCellRanges", nullptr, sizeof(GpuParticleCellRange), N);
        make("g_ParticleOwningSoftBodyIndices", owners.data(), sizeof(unsigned), N);
        make("g_FluidSurfaceBodyParams", &surface, sizeof(surface), 1);
        make("g_ParticleRadii", radii.data(), sizeof(float), N);
        for (const char *name : {"g_ParticleAdjacencyOffsets", "g_ParticleAdjacencyCounts",
                                 "g_ParticleAdjacencyIndices"})
            make(name, zeros.data(), sizeof(unsigned), N);

        auto rebuildGrid = [&] {
            std::array<GpuParticleBroadPhaseEntry, N> entries{};
            std::array<GpuMortonCodeElement, N> keys{};
            std::array<GpuParticleCellRange, N> ranges{};
            for (unsigned i = 0; i < N; ++i)
            {
                auto &entry = entries[i];
                entry.cellX = int(std::floor(positions[i].x));
                entry.cellY = int(std::floor(positions[i].y));
                entry.cellZ = int(std::floor(positions[i].z));
                entry.cellKey = cellKey(entry.cellX, entry.cellY, entry.cellZ);
                entry.particleIndex = i;
                keys[i] = {entry.cellKey, i};
            }
            std::stable_sort(keys.begin(), keys.end(), [](auto a, auto b) {
                return a.mortonCode < b.mortonCode;
            });
            unsigned used = 0;
            for (unsigned i = 0; i < N; ++i)
            {
                if (i == 0 || keys[i].mortonCode != keys[i - 1].mortonCode)
                    ranges[used++] = {keys[i].mortonCode, i, i + 1, 0};
                else ranges[used - 1].endIndex = i + 1;
            }
            update("g_ParticleBroadPhaseEntries", entries);
            update("g_SortedParticleBroadPhaseKeys", keys);
            update("g_ParticleCellRanges", ranges);
            update("g_ParticlePositionsInvMass", positions);
        };
        gpu::ShaderSourceProvider sources(device.shaderSourceConfig());
        gpu::GpuComputePass neighbors, countPairs, emitPairs;
        auto init = [&](auto &pass, const auto &definition) {
            check(pass.initialize(device, sources.streamFactory(), mask, definition) &&
                  pass.createVariants(1), "Shader initialization failed");
        };
        init(neighbors, passdefs::kBuildFluidNeighborPairs);
        init(countPairs, passdefs::kCountParticleParticleCandidatePairs);
        init(emitPairs, passdefs::kEmitParticleParticleCandidatePairs);
        auto dispatch = [&](auto &pass, const auto &definition, bool emit = false) {
            std::vector<gpu::GpuBufferBinding> bindings;
            for (size_t i = 0; i < definition.variableCount; ++i)
            {
                const char *name = definition.variables[i].Name;
                const std::string key(name);
                const bool writable = key == "g_FluidNeighborPairs" ||
                    key == "g_FluidNeighborCellRanges" || key == "g_ParticleCandidatePairs" ||
                    (key == "g_CandidateCounts" && !emit);
                bindings.push_back({name, buffers.at(key), writable ? BUFFER_VIEW_UNORDERED_ACCESS
                                                                   : BUFFER_VIEW_SHADER_RESOURCE});
            }
            update("PhysicsParticleDispatchConstantsBuffer", constants);
            bool ok = false;
            switch (bindings.size())
            {
                case 13: ok = dispatchBindings<13>(pass, ctx, bindings); break;
                case 14: ok = dispatchBindings<14>(pass, ctx, bindings); break;
                case 16: ok = dispatchBindings<16>(pass, ctx, bindings); break;
                default: throw std::runtime_error("Unexpected shader resource count");
            }
            check(ok, "Shader dispatch failed");
        };
        auto snapshot = [&] {
            std::array<unsigned, N> counts{};
            std::array<GpuParticleCandidatePair, N * K> pairs{};
            read("g_CandidateCounts", counts);
            read("g_FluidNeighborPairs", pairs);
            std::vector<unsigned> result;
            for (unsigned i = 0; i < N; ++i)
            {
                result.push_back(counts[i]);
                for (unsigned j = 0; j < counts[i]; ++j)
                    result.push_back(pairs[i * constants.maxFluidNeighborhood + j].indexB);
            }
            return result;
        };
        for (unsigned grid = 0; grid < 2; ++grid)
        {
            rebuildGrid();
            for (unsigned capacity : {K, 1u})
            {
                constants.maxFluidNeighborhood = capacity;
                constants.iterationIndex = 0;
                constants.reuseFluidNeighborCells = 0;
                dispatch(neighbors, passdefs::kBuildFluidNeighborPairs);
                auto before = snapshot();
                deltas[1].x = .4f; // Leave particle 0's support.
                deltas[2].x = -.2f; // Enter it, despite not being a previous neighbor.
                update("g_FluidIterationDelta", deltas);
                constants.iterationIndex = 1;
                constants.reuseFluidNeighborCells = 1;
                dispatch(neighbors, passdefs::kBuildFluidNeighborPairs);
                auto cached = snapshot();
                check(cached != before, "Fixture did not exercise changing neighbors");
                constants.reuseFluidNeighborCells = 0;
                dispatch(neighbors, passdefs::kBuildFluidNeighborPairs);
                check(cached == snapshot(), "Cached and fresh neighbor searches differ");
            }
            for (auto &position : positions) position.x += 3.25f;
        }

        // With triangle collision enabled, overlapping fluid/tissue points must
        // consume no candidate slots; disabling it must preserve legacy contacts.
        for (unsigned enabled : {1u, 0u})
        {
            surface.collision.x = float(enabled);
            update("g_FluidSurfaceBodyParams", surface);
            dispatch(countPairs, passdefs::kCountParticleParticleCandidatePairs);
            std::array<unsigned, N> counts{}, offsets{};
            read("g_CandidateCounts", counts);
            unsigned total = 0;
            for (unsigned i = 0; i < N; ++i) { offsets[i] = total; total += counts[i]; }
            check(enabled ? total == 0 : total == 5, "Unexpected fluid/tissue candidate count");
            update("g_CandidateOffsets", offsets);
            dispatch(emitPairs, passdefs::kEmitParticleParticleCandidatePairs, true);
            std::array<GpuParticleCandidatePair, N * K> pairs{};
            read("g_ParticleCandidatePairs", pairs);
            for (unsigned i = 0; i < total; ++i)
                check(pairs[i].indexA == 4 || pairs[i].indexB == 4,
                      "Count and emit disagree about the surface filter");
        }
        // An ordinary solid/proxy particle still needs its point contacts, even
        // beside surface-enabled tissue. Solid/solid contacts must also survive.
        surface.collision.x = 1;
        metadata[6].w = 1;
        update("g_FluidSurfaceBodyParams", surface);
        update("g_ParticleBroadPhaseMetadata", metadata);
        dispatch(countPairs, passdefs::kCountParticleParticleCandidatePairs);
        std::array<unsigned, N> solidCounts{};
        read("g_CandidateCounts", solidCounts);
        unsigned solidTotal = 0;
        for (auto count : solidCounts) solidTotal += count;
        check(solidTotal == 6, "Early rejection suppressed ordinary solid/proxy contacts");
        CRESSIM_LOG_INFO("Fluid neighbor cache and early surface rejection checks passed");
        return 0;
    }
    catch (const std::exception &error)
    {
        CRESSIM_LOG_ERROR("Fluid neighbor search test: {}", error.what());
        return 1;
    }
}
