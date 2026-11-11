#include "common/logger.h"
#include "engine/runtime.h"
#include "gpu/gpu_compute_pass.h"
#include "gpu/shader_source_provider.h"
#include "physics/rigid_body_common.h"

#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace cressim::neo;
using namespace Diligent;

namespace
{
void check(bool value, const char *message)
{
    if (!value) throw std::runtime_error(message);
}
} // namespace

// Exercise the actual render-data shader with controlled neighbors and cloth.
// No simulation step: appearance must never change physical positions.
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
        auto buffer = [&](const void *data, unsigned stride, unsigned count, BIND_FLAGS flags) {
            BufferDesc desc{};
            desc.Name = "FluidDrop.Fixture";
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
            RefCntAutoPtr<IBuffer> result;
            backend.renderDevice->CreateBuffer(desc, data ? &initial : nullptr, &result);
            check(result != nullptr, "Buffer allocation failed");
            return result;
        };
        constexpr unsigned count = 12, neighbors = 8;
        constexpr float radius = .1f;
        std::array<float4, count> positions{};
        positions[0] = {0, radius, 0, 1};
        for (unsigned i = 1; i <= neighbors; ++i)
        {
            const float angle = float(i) * 6.2831853f / neighbors;
            positions[i] = {.15f * std::cos(angle), radius, .15f * std::sin(angle), 1};
        }
        positions[9] = {-2, 0, -2, 0};
        positions[10] = {0, 0, 2, 0};
        positions[11] = {2, 0, -2, 0};
        std::array<float, count> radii;
        radii.fill(radius);
        std::array<unsigned, count> kinds{}, owners{}, materials{}, counts{};
        owners.fill(~0u);
        for (unsigned i = 0; i <= neighbors; ++i)
            kinds[i] = 1;
        for (unsigned i = 9; i < count; ++i)
            owners[i] = 0;
        std::array<uint4, count * neighbors> pairs{};
        for (unsigned i = 0; i < neighbors; ++i)
            pairs[i] = {0, 0, i + 1, 0};
        std::array<uint4, count * 16> refs;
        refs.fill(uint4{~0u, ~0u, ~0u, ~0u});
        refs[0] = {9, 10, 11, 7};
        std::array<float, 12> material{};
        material[2] = .3f; // Shader GpuFluidMaterial.smoothingRadius.
        std::array<float4, 2> body{{{1, 0, 0, 3}, {0, 0, 0, 0}}};
        physics::GpuParticleDispatchConstants constants{};
        constants.particleCount = count;
        constants.maxFluidNeighborhood = neighbors;
        constants.fluidSurfaceTriangleCount = 1;
        auto cbuf = buffer(&constants, sizeof(constants), 1, BIND_UNIFORM_BUFFER);
        auto pos = buffer(positions.data(), sizeof(float4), count, BIND_SHADER_RESOURCE);
        auto rad = buffer(radii.data(), sizeof(float), count, BIND_SHADER_RESOURCE);
        auto kind = buffer(kinds.data(), sizeof(unsigned), count, BIND_SHADER_RESOURCE);
        auto owner = buffer(owners.data(), sizeof(unsigned), count, BIND_SHADER_RESOURCE);
        auto mats = buffer(materials.data(), sizeof(unsigned), count, BIND_SHADER_RESOURCE);
        auto mat = buffer(material.data(), sizeof(material), 1, BIND_SHADER_RESOURCE);
        auto num = buffer(counts.data(), sizeof(unsigned), count, BIND_SHADER_RESOURCE);
        auto pair = buffer(pairs.data(), sizeof(uint4), pairs.size(), BIND_SHADER_RESOURCE);
        auto ref = buffer(refs.data(), sizeof(uint4), refs.size(), BIND_SHADER_RESOURCE);
        auto bodies = buffer(body.data(), sizeof(body), 1, BIND_SHADER_RESOURCE);
        std::array<RefCntAutoPtr<IBuffer>, 4> output;
        for (auto &out : output)
            out = buffer(nullptr, sizeof(float4), count,
                         BIND_SHADER_RESOURCE | BIND_UNORDERED_ACCESS);
        const std::array bindings{
            gpu::GpuBufferBinding{"PhysicsParticleDispatchConstantsBuffer", cbuf,
                                  BUFFER_VIEW_SHADER_RESOURCE},
            gpu::GpuBufferBinding{"g_ParticlePositionsInvMass", pos, BUFFER_VIEW_SHADER_RESOURCE},
            gpu::GpuBufferBinding{"g_ParticleRadii", rad, BUFFER_VIEW_SHADER_RESOURCE},
            gpu::GpuBufferBinding{"g_ParticleKinds", kind, BUFFER_VIEW_SHADER_RESOURCE},
            gpu::GpuBufferBinding{"g_ParticleOwningSoftBodyIndices", owner,
                                  BUFFER_VIEW_SHADER_RESOURCE},
            gpu::GpuBufferBinding{"g_FluidMaterialIndices", mats, BUFFER_VIEW_SHADER_RESOURCE},
            gpu::GpuBufferBinding{"g_FluidMaterials", mat, BUFFER_VIEW_SHADER_RESOURCE},
            gpu::GpuBufferBinding{"g_FluidNeighborCounts", num, BUFFER_VIEW_SHADER_RESOURCE},
            gpu::GpuBufferBinding{"g_FluidNeighborPairs", pair, BUFFER_VIEW_SHADER_RESOURCE},
            gpu::GpuBufferBinding{"g_FluidSoftSurfaceSampleRefs", ref, BUFFER_VIEW_SHADER_RESOURCE},
            gpu::GpuBufferBinding{"g_FluidSurfaceBodyParams", bodies, BUFFER_VIEW_SHADER_RESOURCE},
            gpu::GpuBufferBinding{"g_FluidAnisotropy1RW", output[0], BUFFER_VIEW_UNORDERED_ACCESS},
            gpu::GpuBufferBinding{"g_FluidAnisotropy2RW", output[1], BUFFER_VIEW_UNORDERED_ACCESS},
            gpu::GpuBufferBinding{"g_FluidAnisotropy3RW", output[2], BUFFER_VIEW_UNORDERED_ACCESS},
            gpu::GpuBufferBinding{"g_FluidRenderOffsetsRW", output[3],
                                  BUFFER_VIEW_UNORDERED_ACCESS},
        };
        std::vector<ShaderResourceVariableDesc> vars;
        for (const auto &binding : bindings)
            vars.push_back(
                {SHADER_TYPE_COMPUTE, binding.variableName, SHADER_RESOURCE_VARIABLE_TYPE_MUTABLE});
        gpu::GpuComputePassDefinition definition{
            "physics/fluid/render/physics_fluid_build_render_anisotropy.cs.hlsl",
            "FluidDrop.Shape.CS", "FluidDrop.Shape.PSO", vars.data(), vars.size()};
        gpu::ShaderSourceProvider source(device.shaderSourceConfig());
        gpu::GpuComputePass pass;
        check(pass.initialize(device, source.streamFactory(), mask, definition),
              "Shader initialization failed");
        BufferDesc stagingDesc{};
        stagingDesc.Name = "FluidDrop.Readback";
        stagingDesc.Size = sizeof(positions);
        stagingDesc.Usage = USAGE_STAGING;
        stagingDesc.CPUAccessFlags = CPU_ACCESS_READ;
        stagingDesc.ImmediateContextMask = mask;
        RefCntAutoPtr<IBuffer> staging;
        backend.renderDevice->CreateBuffer(stagingDesc, nullptr, &staging);
        check(staging != nullptr, "Readback allocation failed");
        auto read = [&](IBuffer *input) {
            ctx->CopyBuffer(input, 0, RESOURCE_STATE_TRANSITION_MODE_TRANSITION, staging, 0,
                            sizeof(positions), RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
            ctx->Flush();
            ctx->WaitForIdle();
            void *mapped = nullptr;
            ctx->MapBuffer(staging, MAP_READ, MAP_FLAG_DO_NOT_WAIT, mapped);
            check(mapped != nullptr, "Readback failed");
            std::array<float4, count> values;
            std::memcpy(values.data(), mapped, sizeof(values));
            ctx->UnmapBuffer(staging, MAP_READ);
            return values;
        };
        auto run = [&] {
            ctx->UpdateBuffer(pos, 0, sizeof(positions), positions.data(),
                              RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
            ctx->UpdateBuffer(num, 0, sizeof(counts), counts.data(),
                              RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
            ctx->UpdateBuffer(bodies, 0, sizeof(body), body.data(),
                              RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
            check(pass.dispatch(ctx, 0, bindings, 1), "Shape dispatch failed");
            std::array<float4, 4> result;
            for (unsigned i = 0; i < 4; ++i)
                result[i] = read(output[i])[0];
            const auto unchanged = read(pos);
            check(std::memcmp(unchanged.data(), positions.data(), sizeof(positions)) == 0,
                  "Render pass changed physical positions");
            for (const auto &v : result)
                check(std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) &&
                          std::isfinite(v.w),
                      "Nonfinite render shape");
            return result;
        };
        const auto isolated = run();
        check(isolated[0].w > 1.5f * radius && isolated[1].w > 1.5f * radius,
              "Isolated resting droplet did not spread");
        check(isolated[2].w < .5f * radius && std::abs(isolated[2].y) > .99f,
              "Drop thickness is not aligned with tissue");
        check(std::abs(isolated[0].w * isolated[1].w * isolated[2].w - radius * radius * radius) <
                  1e-6f,
              "Isolated spreading changed ellipsoid volume");
        check(std::abs(radius + isolated[3].y - isolated[2].w) < 1e-5f,
              "Flattened drop floats above tissue");
        positions[0].y = .3f;
        const auto airborne = run();
        for (unsigned i = 0; i < 3; ++i)
            check(std::abs(airborne[i].w - radius) < 1e-6f, "Airborne drop was flattened");
        check(airborne[3].w == 0 && airborne[3].y == 0, "Stale contact offset after detachment");
        positions[0].y = radius;
        counts[0] = 8;
        const auto pool = run();
        check(pool[3].w == 0, "Dense pool received isolated-drop spreading");
        // A neighbor entering the search range must not trigger a shape switch.
        counts[0] = 3;
        const auto three = run();
        counts[0] = 4;
        positions[4] = {.299999f, radius, 0, 1};
        const auto four = run();
        for (unsigned i = 0; i < 4; ++i)
            check(std::abs(three[i].w - four[i].w) < 1e-4f,
                  "Neighbor entry changed shape abruptly");
        counts[0] = 0;
        positions[0].y = .18f - 1e-6f;
        const auto departing = run();
        check(std::abs(departing[2].w - radius) < 1e-5f && std::abs(departing[3].y) < 1e-5f,
              "Detachment transition is discontinuous");
        positions[0].y = radius;
        body[0].w = 0; // Volumetric tube: do not apply cloth spreading.
        const auto tube = run();
        check(std::abs(tube[2].w - radius) < 1e-6f && tube[3].w == 0,
              "Cloth spreading altered the volumetric tube path");
        body[0].w = 3;
        for (auto &p : positions)
        {
            const float y = p.y, z = p.z;
            p.y = (y - z) * .70710678f;
            p.z = (y + z) * .70710678f;
        }
        const auto tilted = run();
        check(std::abs((tilted[2].y + tilted[2].z) * .70710678f) > .99f,
              "Drop flattened toward the screen rather than tilted tissue");
        CRESSIM_LOG_INFO(
            "Surface-drop tests passed: resting/airborne/pool/transition/volume/tilted cloth.");
        return 0;
    }
    catch (const std::exception &error)
    {
        CRESSIM_LOG_ERROR(error.what());
        return 1;
    }
}
