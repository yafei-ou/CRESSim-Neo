#include "common/logger.h"
#include "engine/runtime.h"
#include "gpu/gpu_compute_pass.h"
#include "gpu/shader_source_provider.h"
#include "physics/physics_pass_definitions.h"
#include "physics/rigid_body_common.h"
#include "DiligentEngine/DiligentCore/Graphics/GraphicsEngine/interface/Query.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cressim::neo;
using namespace cressim::neo::physics;
using namespace cressim::neo::physics::passdefs;
using namespace Diligent;

namespace
{
void check(bool ok, const char *message)
{
    if (!ok) throw std::runtime_error(message);
}
using Buffer = RefCntAutoPtr<IBuffer>;
constexpr auto srv = BUFFER_VIEW_SHADER_RESOURCE;
constexpr auto uav = BUFFER_VIEW_UNORDERED_ACCESS;
unsigned groups(unsigned n) { return (n + 63u) / 64u; }
}

// Run the real old/new sort shaders and the existing hierarchical GPU scan.
// Compare every key AND original index, including equal keys across groups.
int main(int argc, char **argv)
{
    try
    {
        engine::Runtime runtime;
        engine::RuntimeConfig config{};
        config.gpuDeviceDesc.enableValidation = true;
        check(runtime.initialize(config), "Runtime initialization failed");
        auto &device = *runtime.getGpuDevice();
        gpu::GpuGraphicsBackendContext backend{};
        check(device.tryGetGraphicsBackendContext(backend), "Graphics context missing");
        auto *ctx = backend.graphicsContext;
        auto *dev = backend.renderDevice;
        const auto mask = gpu::contextMaskForId(backend.contextId);
        gpu::ShaderSourceProvider sources(device.shaderSourceConfig());
        gpu::GpuComputePass histogram, scatter4, classify, finalize, scatter1, scan, add;
        auto init = [&](auto &pass, const auto &definition) {
            check(pass.initialize(device, sources.streamFactory(), mask, definition),
                  "Shader initialization failed");
        };
        init(histogram, kRadix4Histogram); init(scatter4, kRadix4Scatter);
        init(classify, kRadixClassify); init(finalize, kRadixFinalize);
        init(scatter1, kRadixScatter); init(scan, kScanBlock); init(add, kScanAddOffsets);
        auto make = [&](unsigned stride, unsigned count, bool uniform = false) {
            Buffer buffer;
            BufferDesc desc{};
            desc.Name = "RadixSort.TestBuffer";
            desc.Size = Uint64(stride) * std::max(count, 1u);
            desc.ImmediateContextMask = mask;
            desc.BindFlags = uniform ? BIND_UNIFORM_BUFFER : BIND_SHADER_RESOURCE | BIND_UNORDERED_ACCESS;
            if (!uniform) { desc.Mode = BUFFER_MODE_STRUCTURED; desc.ElementByteStride = stride; }
            dev->CreateBuffer(desc, nullptr, &buffer);
            check(buffer != nullptr, "Buffer allocation failed");
            return buffer;
        };
        auto radixConstants = make(16, 1, true);
        auto scanDispatch = make(16, 1, true);
        auto scanConstants = make(16, 8);
        auto meta = make(4, 1);
        std::array<Buffer, 8> sums, offsets;
        // Large enough for the maximum test, including the old per-element scan.
        unsigned capacity = 65537u;
        auto flags = make(4, capacity), prefix = make(4, capacity);
        auto a = make(8, capacity), b = make(8, capacity);
        for (unsigned level = 0, n = capacity; level < sums.size(); ++level)
        {
            n = groups(n);
            sums[level] = make(4, n); offsets[level] = make(4, n);
        }
        auto update = [&](IBuffer *buffer, const auto &value) {
            ctx->UpdateBuffer(buffer, 0, sizeof(value), &value,
                              RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
        };
        std::function<void(IBuffer *, IBuffer *, unsigned, unsigned)> scanLevel;
        scanLevel = [&](IBuffer *input, IBuffer *output, unsigned n, unsigned level) {
            const GpuPhysicsScanDispatchConstants dispatch{level, 0, 0, 0};
            update(scanDispatch, dispatch);
            const std::array bindings{
                gpu::GpuBufferBinding{"PhysicsScanDispatchConstantsBuffer", scanDispatch, srv},
                gpu::GpuBufferBinding{"g_ScanConstants", scanConstants, srv},
                gpu::GpuBufferBinding{"g_ScanInput", input, srv},
                gpu::GpuBufferBinding{"g_ScanOutput", output, uav},
                gpu::GpuBufferBinding{"g_BlockSums", sums[level], uav}};
            check(scan.dispatch(ctx, 0, bindings, groups(n)), "Scan failed");
            if (groups(n) > 1)
            {
                scanLevel(sums[level], offsets[level], groups(n), level + 1);
                update(scanDispatch, dispatch);
                const std::array addBindings{
                    gpu::GpuBufferBinding{"PhysicsScanDispatchConstantsBuffer", scanDispatch, srv},
                    gpu::GpuBufferBinding{"g_ScanConstants", scanConstants, srv},
                    gpu::GpuBufferBinding{"g_ScannedBlockOffsets", offsets[level], srv},
                    gpu::GpuBufferBinding{"g_ScanOutput", output, uav}};
                check(add.dispatch(ctx, 0, addBindings, groups(n)), "Scan offsets failed");
            }
        };
        auto sort = [&](const std::vector<GpuMortonCodeElement> &input, bool wide,
                        bool measure = false) {
            const unsigned n = static_cast<unsigned>(input.size());
            if (n == 0) return 0.0;
            ctx->UpdateBuffer(a, 0, n * sizeof(input[0]), input.data(),
                              RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
            RefCntAutoPtr<IQuery> timer;
            if (measure)
            {
                QueryDesc desc{}; desc.Name = "RadixSort.Duration"; desc.Type = QUERY_TYPE_DURATION;
                dev->CreateQuery(desc, &timer);
                check(timer != nullptr, "Timer creation failed");
                ctx->BeginQuery(timer);
            }
            IBuffer *in = a, *out = b;
            for (unsigned bit = 0; bit < 32; bit += wide ? 4 : 1)
            {
                const GpuPhysicsRadixConstants constants{n, bit, 0, 0};
                update(radixConstants, constants);
                const std::array classifyBindings{
                    gpu::GpuBufferBinding{"PhysicsRadixConstantsBuffer", radixConstants, srv},
                    gpu::GpuBufferBinding{"g_MortonCodesIn", in, srv},
                    gpu::GpuBufferBinding{"g_RadixBitFlags", flags, uav}};
                check((wide ? histogram : classify).dispatch(ctx, 0, classifyBindings, groups(n)),
                      "Histogram/classify failed");
                const unsigned scanCount = wide ? 16u * groups(n) : n;
                std::array<GpuPhysicsScanConstants, 8> constantsByLevel{};
                for (unsigned level = 0, count = scanCount; level < 8; ++level)
                {
                    constantsByLevel[level].elementCount = count;
                    constantsByLevel[level].hasParentOffsets = groups(count) > 1u;
                    count = groups(count) > 1u ? groups(count) : 0u;
                }
                update(scanConstants, constantsByLevel);
                scanLevel(flags, prefix, scanCount, 0);
                if (wide)
                {
                    const std::array bindings{
                        gpu::GpuBufferBinding{"PhysicsRadixConstantsBuffer", radixConstants, srv},
                        gpu::GpuBufferBinding{"g_MortonCodesIn", in, srv},
                        gpu::GpuBufferBinding{"g_RadixBitOffsets", prefix, srv},
                        gpu::GpuBufferBinding{"g_MortonCodesOut", out, uav}};
                    check(scatter4.dispatch(ctx, 0, bindings, groups(n)), "Four-bit scatter failed");
                }
                else
                {
                    const std::array finishBindings{
                        gpu::GpuBufferBinding{"PhysicsRadixConstantsBuffer", radixConstants, srv},
                        gpu::GpuBufferBinding{"g_RadixBitFlags", flags, srv},
                        gpu::GpuBufferBinding{"g_RadixBitOffsets", prefix, srv},
                        gpu::GpuBufferBinding{"g_RadixMeta", meta, uav}};
                    check(finalize.dispatch(ctx, 0, finishBindings, 1), "Finalize failed");
                    const std::array bindings{
                        gpu::GpuBufferBinding{"PhysicsRadixConstantsBuffer", radixConstants, srv},
                        gpu::GpuBufferBinding{"g_MortonCodesIn", in, srv},
                        gpu::GpuBufferBinding{"g_RadixBitFlags", flags, srv},
                        gpu::GpuBufferBinding{"g_RadixBitOffsets", prefix, srv},
                        gpu::GpuBufferBinding{"g_RadixMeta", meta, srv},
                        gpu::GpuBufferBinding{"g_MortonCodesOut", out, uav}};
                    check(scatter1.dispatch(ctx, 0, bindings, groups(n)), "One-bit scatter failed");
                }
                std::swap(in, out);
            }
            if (timer) ctx->EndQuery(timer);
            check(in == a.RawPtr(), "Sorted output not in original buffer");
            BufferDesc readDesc{};
            readDesc.Name = "RadixSort.Readback"; readDesc.Size = n * sizeof(input[0]);
            readDesc.Usage = USAGE_STAGING; readDesc.CPUAccessFlags = CPU_ACCESS_READ;
            readDesc.ImmediateContextMask = mask;
            Buffer readback;
            dev->CreateBuffer(readDesc, nullptr, &readback);
            check(readback != nullptr, "Readback allocation failed");
            ctx->CopyBuffer(in, 0, RESOURCE_STATE_TRANSITION_MODE_TRANSITION, readback, 0,
                            readDesc.Size, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
            ctx->Flush(); ctx->WaitForIdle();
            auto expected = input;
            std::stable_sort(expected.begin(), expected.end(), [](const auto &x, const auto &y) {
                return x.mortonCode < y.mortonCode;
            });
            void *data = nullptr;
            ctx->MapBuffer(readback, MAP_READ, MAP_FLAG_DO_NOT_WAIT, data);
            check(data != nullptr, "Readback mapping failed");
            const bool same = std::memcmp(data, expected.data(), readDesc.Size) == 0;
            ctx->UnmapBuffer(readback, MAP_READ);
            check(same, wide ? "Four-bit sort differs from stable reference" : "Old sort differs from reference");
            double ms = 0;
            if (timer)
            {
                QueryDataDuration duration{};
                check(timer->GetData(&duration, sizeof(duration)), "Timing result unavailable");
                ms = 1000.0 * double(duration.Duration) / double(duration.Frequency);
            }
            return ms;
        };
        std::mt19937 random(42);
        for (unsigned n : {0u, 1u, 2u, 31u, 32u, 33u, 63u, 64u, 65u, 255u, 256u, 257u,
                           1044u, 4097u, 16385u, 65537u})
        {
            std::vector<GpuMortonCodeElement> input(n);
            for (unsigned mode = 0; mode < 4; ++mode)
            {
                for (unsigned i = 0; i < n; ++i)
                {
                    const unsigned key = mode == 0 ? static_cast<unsigned>(random()) :
                        mode == 1 ? 0xffffffffu : mode == 2 ? (i % 7u) * 0x24924924u : n - i;
                    input[i] = {key, n - i}; // Payload deliberately not in ascending order.
                }
                sort(input, false); sort(input, true);
            }
        }
        CRESSIM_LOG_INFO("Old and eight-round sorts match stable reference: 64 cases.\n");
        if (argc > 1 && std::string(argv[1]) == "--benchmark")
        {
            for (unsigned n : {1044u, 16385u})
            {
                std::vector<GpuMortonCodeElement> input(n);
                for (unsigned i = 0; i < n; ++i) input[i] = {static_cast<unsigned>(random()), i};
                sort(input, false); sort(input, true); // Warm up both paths.
                std::vector<double> oldTimes, newTimes;
                for (unsigned trial = 0; trial < 7; ++trial)
                {
                    oldTimes.push_back(sort(input, false, true));
                    newTimes.push_back(sort(input, true, true));
                }
                std::sort(oldTimes.begin(), oldTimes.end()); std::sort(newTimes.begin(), newTimes.end());
                CRESSIM_LOG_INFO("Sort benchmark n=", n, " old_ms=", oldTimes[3],
                                 " new_ms=", newTimes[3], " speedup=", oldTimes[3] / newTimes[3], "\n");
            }
        }
        return 0;
    }
    catch (const std::exception &e) { CRESSIM_LOG_ERROR(e.what()); return 1; }
}
