#pragma once

#include "gpu/gpu_device.h"
#include <memory>

namespace cressim::neo::physics
{
class PhysicsWorld;
class PhysicsSceneGpuState;
namespace experimental
{
// Deliberately isolated first stage of the new backend. Numerical response
// remains in the existing solver while CUDA owns persistent boundary sampling.
class CudaSceneBackend
{
  public:
    CudaSceneBackend();
    ~CudaSceneBackend();
    static bool isSupportedBuild();
    bool prepare(gpu::GpuDevice &device, PhysicsSceneGpuState &state, const PhysicsWorld &world);
    bool findSurfaceNeighbors(Diligent::IDeviceContext *context, PhysicsSceneGpuState &state);

  private:
    struct Impl;
    std::unique_ptr<Impl> mImpl;
};
} // namespace experimental
} // namespace cressim::neo::physics
