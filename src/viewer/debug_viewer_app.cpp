#include "viewer/debug_viewer_app.h"
#include "viewer/fixed_step_clock.h"

#include "common/logger.h"
#include "common/math_utils_runtime.h"
#include "engine/components.h"

#if defined(__APPLE__)
#include "viewer/macos_glfw_native_window.h"
#endif

#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif

#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <optional>
#include <sstream>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cressim::neo::viewer
{

namespace
{

using cressim::neo::engine::CameraComponent;
using cressim::neo::engine::TransformComponent;

std::string shellQuote(const std::string &value)
{
    std::string quoted{"'"};
    for (const char character : value)
    {
        if (character == '\'')
            quoted += "'\\\"'\\\"'";
        else
            quoted += character;
    }
    return quoted + "'";
}

class FfmpegVideoWriter
{
public:
    bool open(const std::filesystem::path &path, std::uint32_t width, std::uint32_t height,
              std::uint32_t fps)
    {
        std::filesystem::create_directories(path.parent_path());
        const std::string command =
            "ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s " + std::to_string(width) +
            "x" + std::to_string(height) + " -r " + std::to_string(fps) +
            " -i - -an -c:v libx264 -pix_fmt yuv420p -movflags +faststart " +
            shellQuote(path.string());
#if defined(_WIN32)
        mPipe = _popen(command.c_str(), "wb");
#else
        mPipe = popen(command.c_str(), "w");
#endif
        return mPipe != nullptr;
    }

    bool write(const std::vector<std::uint8_t> &rgb)
    {
        return mPipe != nullptr && std::fwrite(rgb.data(), 1u, rgb.size(), mPipe) == rgb.size();
    }

    bool close()
    {
        if (mPipe == nullptr) return true;
#if defined(_WIN32)
        const int status = _pclose(mPipe);
#else
        const int status = pclose(mPipe);
#endif
        mPipe = nullptr;
        return status == 0;
    }

    ~FfmpegVideoWriter()
    {
        (void)close();
    }

private:
    FILE *mPipe = nullptr;
};

bool readbackToRgb(const gpu::GpuRenderTargetReadbackEvent &event, graphics::ToneMapper toneMapper,
                   float exposure, std::vector<std::uint8_t> &outRgb)
{
    const std::uint32_t bytesPerPixel =
        event.colorFormat == Diligent::TEX_FORMAT_RGBA16_FLOAT ? 8u : 4u;
    if (event.colorWidth == 0u || event.colorHeight == 0u ||
        event.colorRowStrideBytes < event.colorWidth * bytesPerPixel || event.colorBytes.empty())
        return false;
    outRgb.resize(static_cast<std::size_t>(event.colorWidth) * event.colorHeight * 3u);
    const auto halfToFloat = [](std::uint16_t value)
    {
        const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000u) << 16u;
        std::uint32_t exponent = (value >> 10u) & 0x1fu, mantissa = value & 0x03ffu, bits = 0u;
        if (exponent == 0u)
        {
            if (mantissa != 0u)
            {
                exponent = 113u;
                while ((mantissa & 0x400u) == 0u)
                {
                    mantissa <<= 1u;
                    --exponent;
                }
                bits = sign | (exponent << 23u) | ((mantissa & 0x3ffu) << 13u);
            }
            else
                bits = sign;
        }
        else if (exponent == 31u)
            bits = sign | 0x7f800000u | (mantissa << 13u);
        else
            bits = sign | ((exponent + 112u) << 23u) | (mantissa << 13u);
        float result = 0.0f;
        std::memcpy(&result, &bits, sizeof(result));
        return result;
    };
    const auto encode = [toneMapper, exposure](float value)
    {
        value = std::max(value * exposure, 0.0f);
        if (toneMapper == graphics::ToneMapper::Reinhard) value /= 1.0f + value;
        return static_cast<std::uint8_t>(
            std::round(std::pow(std::clamp(value, 0.0f, 1.0f), 1.0f / 2.2f) * 255.0f));
    };
    for (std::uint32_t y = 0u; y < event.colorHeight; ++y)
        for (std::uint32_t x = 0u; x < event.colorWidth; ++x)
        {
            const auto *source =
                event.colorBytes.data() + static_cast<std::size_t>(y) * event.colorRowStrideBytes;
            float red, green, blue;
            if (event.colorFormat == Diligent::TEX_FORMAT_RGBA16_FLOAT)
            {
                const auto half = [&](std::size_t offset)
                {
                    return halfToFloat(static_cast<std::uint16_t>(source[offset]) |
                                       (static_cast<std::uint16_t>(source[offset + 1u]) << 8u));
                };
                red   = encode(half(8u * x));
                green = encode(half(8u * x + 2u));
                blue  = encode(half(8u * x + 4u));
            }
            else if (event.colorFormat == Diligent::TEX_FORMAT_BGRA8_UNORM ||
                     event.colorFormat == Diligent::TEX_FORMAT_BGRA8_UNORM_SRGB)
            {
                red   = source[4u * x + 2u];
                green = source[4u * x + 1u];
                blue  = source[4u * x];
            }
            else
            {
                red   = source[4u * x];
                green = source[4u * x + 1u];
                blue  = source[4u * x + 2u];
            }
            const std::size_t target = (static_cast<std::size_t>(y) * event.colorWidth + x) * 3u;
            outRgb[target]           = static_cast<std::uint8_t>(red);
            outRgb[target + 1u]      = static_cast<std::uint8_t>(green);
            outRgb[target + 2u]      = static_cast<std::uint8_t>(blue);
        }
    return true;
}

enum class PresentedOutputMode
{
    Camera,
    ExplicitOutput,
};

enum class PresentedExplicitOutputKind
{
    UltrasoundProbeImage,
    CameraProduct,
};

struct PresentedExplicitOutputEntry
{
    PresentedExplicitOutputKind kind = PresentedExplicitOutputKind::UltrasoundProbeImage;
    common::EntityId entityId        = common::kInvalidEntityId;
    graphics::RenderFrameOptions::PresentedExplicitOutput::SourceKind sourceKind =
        graphics::RenderFrameOptions::PresentedExplicitOutput::SourceKind::Color;
};

std::vector<common::EntityId> sortedCameraEntities(const cressim::neo::engine::World &world)
{
    std::vector<graphics::CameraData> cameras;
    cameras.reserve(world.cameras().size());
    for (const graphics::CameraData &camera : world.cameras())
    {
        if (camera.entityId == common::kInvalidEntityId || camera.cameraSlot == 0xffffffffu ||
            camera.product != graphics::CameraData::Product::ColorDepth ||
            camera.output.mode != gpu::RenderOutputMode::ManagedPrimary)
        {
            continue;
        }
        cameras.push_back(camera);
    }

    std::sort(cameras.begin(), cameras.end(),
              [](const graphics::CameraData &lhs, const graphics::CameraData &rhs)
              {
                  if (lhs.renderOrder != rhs.renderOrder)
                  {
                      return lhs.renderOrder < rhs.renderOrder;
                  }
                  return lhs.entityId < rhs.entityId;
              });

    std::vector<common::EntityId> entities;
    entities.reserve(cameras.size());
    for (const graphics::CameraData &camera : cameras)
    {
        entities.push_back(camera.entityId);
    }
    return entities;
}

std::vector<PresentedExplicitOutputEntry> sortedPresentedExplicitOutputs(
    const cressim::neo::engine::World &world)
{
    std::vector<PresentedExplicitOutputEntry> outputs;
    outputs.reserve(world.ultrasoundProbeComponents().size() + world.cameras().size());

    for (const graphics::CameraData &camera : world.cameras())
    {
        if (camera.entityId == common::kInvalidEntityId || camera.cameraSlot == 0xffffffffu ||
            camera.output.mode != gpu::RenderOutputMode::ExplicitSurface ||
            !camera.output.binding.isValid())
        {
            continue;
        }
        if (camera.product == graphics::CameraData::Product::ColorDepth)
        {
            outputs.push_back(PresentedExplicitOutputEntry{
                PresentedExplicitOutputKind::CameraProduct, camera.entityId,
                graphics::RenderFrameOptions::PresentedExplicitOutput::SourceKind::Color});
            outputs.push_back(PresentedExplicitOutputEntry{
                PresentedExplicitOutputKind::CameraProduct, camera.entityId,
                graphics::RenderFrameOptions::PresentedExplicitOutput::SourceKind::Depth});
        }
        else if (camera.product == graphics::CameraData::Product::Depth)
        {
            outputs.push_back(PresentedExplicitOutputEntry{
                PresentedExplicitOutputKind::CameraProduct, camera.entityId,
                graphics::RenderFrameOptions::PresentedExplicitOutput::SourceKind::Depth});
        }
        else if (camera.product == graphics::CameraData::Product::SegmentationDepth)
        {
            outputs.push_back(PresentedExplicitOutputEntry{
                PresentedExplicitOutputKind::CameraProduct, camera.entityId,
                graphics::RenderFrameOptions::PresentedExplicitOutput::SourceKind::Segmentation});
            outputs.push_back(PresentedExplicitOutputEntry{
                PresentedExplicitOutputKind::CameraProduct, camera.entityId,
                graphics::RenderFrameOptions::PresentedExplicitOutput::SourceKind::Depth});
        }
    }

    for (const auto &[entityId, component] : world.ultrasoundProbeComponents())
    {
        (void)component;
        const engine::UltrasoundProbeResult *result = world.tryGetUltrasoundProbeResult(entityId);
        if (result == nullptr || !result->prepared)
        {
            continue;
        }
        outputs.push_back(PresentedExplicitOutputEntry{
            PresentedExplicitOutputKind::UltrasoundProbeImage, entityId});
    }

    std::sort(outputs.begin(), outputs.end(),
              [](const PresentedExplicitOutputEntry &lhs,
                 const PresentedExplicitOutputEntry &rhs) noexcept
              {
                  if (lhs.kind != rhs.kind)
                  {
                      return lhs.kind < rhs.kind;
                  }
                  if (lhs.entityId != rhs.entityId)
                  {
                      return lhs.entityId < rhs.entityId;
                  }
                  if (lhs.sourceKind != rhs.sourceKind)
                  {
                      return lhs.sourceKind < rhs.sourceKind;
                  }
                  return false;
              });
    return outputs;
}

common::EntityId cyclePresentedCamera(const cressim::neo::engine::World &world,
                                      common::EntityId currentCameraEntity, int direction)
{
    const std::vector<common::EntityId> cameras = sortedCameraEntities(world);
    if (cameras.empty())
    {
        return common::kInvalidEntityId;
    }

    const auto currentIt = std::find(cameras.begin(), cameras.end(), currentCameraEntity);
    if (currentIt == cameras.end())
    {
        return cameras.front();
    }

    const std::ptrdiff_t count        = static_cast<std::ptrdiff_t>(cameras.size());
    const std::ptrdiff_t currentIndex = std::distance(cameras.begin(), currentIt);
    const std::ptrdiff_t wrappedIndex =
        (currentIndex + static_cast<std::ptrdiff_t>(direction) + count) % count;
    return cameras[static_cast<std::size_t>(wrappedIndex)];
}

PresentedExplicitOutputEntry cyclePresentedExplicitOutput(
    const cressim::neo::engine::World &world, PresentedExplicitOutputEntry currentOutput,
    int direction)
{
    const std::vector<PresentedExplicitOutputEntry> outputs = sortedPresentedExplicitOutputs(world);
    if (outputs.empty())
    {
        return {};
    }

    const auto currentIt = std::find_if(outputs.begin(), outputs.end(),
                                        [&](const PresentedExplicitOutputEntry &entry) noexcept
                                        {
                                            return entry.kind == currentOutput.kind &&
                                                   entry.entityId == currentOutput.entityId &&
                                                   entry.sourceKind == currentOutput.sourceKind;
                                        });
    if (currentIt == outputs.end())
    {
        return outputs.front();
    }

    const std::ptrdiff_t count        = static_cast<std::ptrdiff_t>(outputs.size());
    const std::ptrdiff_t currentIndex = std::distance(outputs.begin(), currentIt);
    const std::ptrdiff_t wrappedIndex =
        (currentIndex + static_cast<std::ptrdiff_t>(direction) + count) % count;
    return outputs[static_cast<std::size_t>(wrappedIndex)];
}

float clampSpeed(float speed, float minSpeed, float maxSpeed)
{
    const float clampedMin = std::max(minSpeed, 0.001f);
    const float clampedMax = std::max(maxSpeed, clampedMin);
    return std::max(clampedMin, std::min(speed, clampedMax));
}

float clampPitch(float pitchDegrees)
{
    return std::max(-89.0f, std::min(89.0f, pitchDegrees));
}

Diligent::QuaternionF cameraOrientationFromYawPitch(float yawDegrees, float pitchDegrees)
{
    return common::runtime_math::quaternionFromEulerDegrees(yawDegrees, 0.0f, -pitchDegrees);
}

Diligent::float3 rotateVector(const Diligent::QuaternionF &rotation, const Diligent::float3 &vector)
{
    return rotation.RotateVector(vector);
}

void yawPitchFromRotation(const Diligent::QuaternionF &rotation, float &outYawDegrees,
                          float &outPitchDegrees)
{
    const Diligent::float3 forward = common::runtime_math::safeNormalize(
        rotateVector(rotation, {0.0f, 0.0f, 1.0f}), Diligent::float3{0.0f, 0.0f, 1.0f});
    outYawDegrees   = common::runtime_math::radiansToDegrees(std::atan2(forward.x, forward.z));
    outPitchDegrees = common::runtime_math::radiansToDegrees(
        std::asin(std::max(-1.0f, std::min(forward.y, 1.0f))));
}

bool isPressed(GLFWwindow *window, int key)
{
    return key >= 0 && glfwGetKey(window, key) == GLFW_PRESS;
}

} // namespace

class DebugViewerApp::Impl
{
public:
    struct CameraState
    {
        Diligent::float3 position{};
        float yawDegrees       = 0.0f;
        float pitchDegrees     = 0.0f;
        float moveSpeed        = 3.0f;
        float inputSensitivity = 0.08f;
        float speedBoostScale  = 3.0f;
        float speedSlowScale   = 0.35f;
    };

    struct CameraOutputSettings
    {
        gpu::RenderOutputBinding output{};
        std::uint32_t outputWidth  = 0u;
        std::uint32_t outputHeight = 0u;
    };

    bool initialize(DebugViewerAppDesc desc, engine::RuntimeConfig &inOutRuntimeConfig)
    {
        shutdown();

        mDesc           = desc;
        mDesc.width     = std::max(mDesc.width, 1u);
        mDesc.height    = std::max(mDesc.height, 1u);
        mDesc.moveSpeed = clampSpeed(mDesc.moveSpeed, mDesc.minMoveSpeed, mDesc.maxMoveSpeed);
        mDesc.inputSensitivity = common::runtime_math::clampPositive(mDesc.inputSensitivity, 0.08f);
        mDesc.speedBoostScale  = common::runtime_math::clampPositive(mDesc.speedBoostScale, 1.0f);
        mDesc.speedSlowScale   = common::runtime_math::clampPositive(mDesc.speedSlowScale, 0.35f);
        mDesc.fixedDeltaSeconds =
            common::runtime_math::clampPositive(mDesc.fixedDeltaSeconds, 1.0f / 60.0f);
        mDesc.captureFps    = std::max(mDesc.captureFps, 1u);
        mDesc.simulationFps = std::max(mDesc.simulationFps, 1u);
        if (!mDesc.captureVideoPath.empty() && mDesc.captureFps > mDesc.simulationFps)
        {
            CRESSIM_LOG_ERROR("DebugViewerApp: capture fps cannot exceed simulation fps.\n");
            return false;
        }
        mShowStats = mDesc.showStats;

        if (mDesc.startFullscreen && mDesc.startFullscreenWindowed)
        {
            CRESSIM_LOG_ERROR(
                "DebugViewerApp: fullscreen and fullscreen-windowed cannot both be enabled.");
            return false;
        }

        std::uint32_t effectiveWidth  = mDesc.width;
        std::uint32_t effectiveHeight = mDesc.height;

        inOutRuntimeConfig.gpuDeviceDesc.defaultRenderTargetDesc.colorFormat =
            Diligent::TEX_FORMAT_RGBA16_FLOAT;
        inOutRuntimeConfig.gpuDeviceDesc.presentation.enabled      = mDesc.windowEnabled;
        inOutRuntimeConfig.gpuDeviceDesc.presentation.syncInterval = mDesc.vSync ? 1u : 0u;
        inOutRuntimeConfig.gpuDeviceDesc.presentation.preferredColorFormat =
            Diligent::TEX_FORMAT_UNKNOWN;
        inOutRuntimeConfig.gpuDeviceDesc.presentation.nativeWindow     = nullptr;
        inOutRuntimeConfig.gpuDeviceDesc.presentation.nativeWindowId   = 0;
        inOutRuntimeConfig.gpuDeviceDesc.presentation.nativeDisplay    = nullptr;
        inOutRuntimeConfig.gpuDeviceDesc.presentation.nativeConnection = nullptr;

        if (!mDesc.windowEnabled)
        {
            if (mDesc.startFullscreen || mDesc.startFullscreenWindowed)
            {
                CRESSIM_LOG_WARNING(
                    "DebugViewerApp: fullscreen options require windowEnabled=true; ignoring.");
            }
            inOutRuntimeConfig.gpuDeviceDesc.defaultRenderTargetDesc.width  = effectiveWidth;
            inOutRuntimeConfig.gpuDeviceDesc.defaultRenderTargetDesc.height = effectiveHeight;
            mInitialized                                                    = true;
            mExitRequested.store(false);
            return true;
        }

        if (glfwInit() != GLFW_TRUE)
        {
            CRESSIM_LOG_ERROR("DebugViewerApp: failed to initialize GLFW.");
            return false;
        }
        mGlfwInitialized = true;

        GLFWmonitor *targetMonitor = nullptr;
        int monitorPosX            = 0;
        int monitorPosY            = 0;
        if (mDesc.startFullscreen || mDesc.startFullscreenWindowed)
        {
            GLFWmonitor *primaryMonitor = glfwGetPrimaryMonitor();
            if (primaryMonitor == nullptr)
            {
                CRESSIM_LOG_ERROR(
                    "DebugViewerApp: failed to resolve primary monitor for fullscreen.");
                shutdown();
                return false;
            }

            const GLFWvidmode *mode = glfwGetVideoMode(primaryMonitor);
            if (mode == nullptr)
            {
                CRESSIM_LOG_ERROR("DebugViewerApp: failed to query monitor mode for fullscreen.");
                shutdown();
                return false;
            }

            effectiveWidth  = static_cast<std::uint32_t>(std::max(mode->width, 1));
            effectiveHeight = static_cast<std::uint32_t>(std::max(mode->height, 1));
            if (mDesc.startFullscreen)
            {
                targetMonitor = primaryMonitor;
            }
            else
            {
                glfwGetMonitorPos(primaryMonitor, &monitorPosX, &monitorPosY);
            }
        }

        mDesc.width                                                     = effectiveWidth;
        mDesc.height                                                    = effectiveHeight;
        inOutRuntimeConfig.gpuDeviceDesc.defaultRenderTargetDesc.width  = effectiveWidth;
        inOutRuntimeConfig.gpuDeviceDesc.defaultRenderTargetDesc.height = effectiveHeight;

        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_VISIBLE, mDesc.windowVisible ? GLFW_TRUE : GLFW_FALSE);
        if (mDesc.startFullscreenWindowed)
        {
            glfwWindowHint(GLFW_DECORATED, GLFW_FALSE);
            glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);
        }
        mWindow = glfwCreateWindow(static_cast<int>(mDesc.width), static_cast<int>(mDesc.height),
                                   mDesc.windowTitle.c_str(), targetMonitor, nullptr);
        if (mWindow == nullptr)
        {
            CRESSIM_LOG_ERROR("DebugViewerApp: failed to create window.");
            shutdown();
            return false;
        }

        if (mDesc.startFullscreenWindowed)
        {
            glfwSetWindowPos(mWindow, monitorPosX, monitorPosY);
            glfwSetWindowSize(mWindow, static_cast<int>(mDesc.width),
                              static_cast<int>(mDesc.height));
        }

        glfwSetWindowUserPointer(mWindow, this);
        glfwSetScrollCallback(mWindow, &Impl::scrollCallback);

#if defined(_WIN32)
        inOutRuntimeConfig.gpuDeviceDesc.presentation.nativeWindow = glfwGetWin32Window(mWindow);
#elif defined(__linux__)
        inOutRuntimeConfig.gpuDeviceDesc.presentation.nativeWindowId =
            static_cast<std::uint64_t>(glfwGetX11Window(mWindow));
        inOutRuntimeConfig.gpuDeviceDesc.presentation.nativeDisplay = glfwGetX11Display();
#elif defined(__APPLE__)
        inOutRuntimeConfig.gpuDeviceDesc.presentation.nativeWindow =
            prepareMacOSPresentationView(mWindow);
        if (inOutRuntimeConfig.gpuDeviceDesc.presentation.nativeWindow == nullptr)
        {
            CRESSIM_LOG_ERROR("DebugViewerApp: failed to prepare macOS presentation view.");
            shutdown();
            return false;
        }
#endif

        mInitialized = true;
        mExitRequested.store(false);
        return true;
    }

    bool run(engine::Runtime &runtime, DebugViewerCameraBinding cameraBinding,
             DebugViewerCallbacks callbacks)
    {
        if (!mInitialized)
        {
            return false;
        }
        if (cameraBinding.cameraEntity == common::kInvalidEntityId)
        {
            CRESSIM_LOG_ERROR("DebugViewerApp: camera binding requires a valid entity id.");
            return false;
        }
        if (!mDesc.windowEnabled && mDesc.maxFrames == 0)
        {
            CRESSIM_LOG_ERROR("DebugViewerApp: maxFrames must be > 0 when window is disabled.");
            return false;
        }

        if (runtime.getGpuDevice() == nullptr)
        {
            CRESSIM_LOG_ERROR("DebugViewerApp: runtime has no graphics device.");
            return false;
        }

        auto &world = runtime.getWorld();
        if (!world.isAlive(cameraBinding.cameraEntity))
        {
            CRESSIM_LOG_ERROR("DebugViewerApp: bound camera entity does not exist.");
            return false;
        }

        const std::optional<CameraComponent> existingCamera =
            world.tryGetCamera(cameraBinding.cameraEntity);
        if (!existingCamera)
        {
            CRESSIM_LOG_ERROR("DebugViewerApp: bound entity has no CameraComponent.");
            return false;
        }

        CameraState cameraState = makeDefaultCameraState(cameraBinding);
        if (!tryLoadCameraPose(world, cameraBinding.cameraEntity, cameraState))
        {
            CRESSIM_LOG_ERROR("DebugViewerApp: failed to resolve bound camera transform.");
            return false;
        }

        std::unordered_map<common::EntityId, CameraState> initialCameraStates;
        initialCameraStates.emplace(cameraBinding.cameraEntity, cameraState);
        mLookActive         = false;
        mAccumulatedScrollY = 0.0;
        mKeyIsDown.clear();
        mExitRequested.store(false);

        mLastTickTime = std::chrono::steady_clock::now();
        common::FrameContext frame{};
        const float physicsStepSeconds =
            std::clamp(mDesc.fixedDeltaSeconds, 1.0f / 240.0f, 0.1f);
        FixedStepClock physicsClock(physicsStepSeconds);
        frame.deltaSeconds                     = mDesc.fixedDeltaSeconds;
        common::EntityId presentedCameraEntity = cameraBinding.cameraEntity;
        PresentedExplicitOutputEntry presentedExplicitOutput{};
        PresentedOutputMode presentedOutputMode     = PresentedOutputMode::Camera;
        common::EntityId outputOverrideCameraEntity = common::kInvalidEntityId;
        graphics::RenderFrameOptions initialOptions = runtime.renderFrameOptions();
        initialOptions.presentedCameraEntity        = presentedCameraEntity;
        initialOptions.presentedExplicitOutput      = std::nullopt;
        initialOptions.presentationTarget           = std::nullopt;
        initialOptions.debugParticles.enabled       = mDesc.enableDebugParticles;
        runtime.setRenderFrameOptions(initialOptions);

        if (const std::optional<CameraComponent> presentedCamera =
                world.tryGetCamera(presentedCameraEntity);
            !presentedCamera.has_value() ||
            presentedCamera->product != CameraComponent::Product::ColorDepth)
        {
            const std::vector<common::EntityId> colorCameras = sortedCameraEntities(world);
            if (!colorCameras.empty())
            {
                presentedCameraEntity = colorCameras.front();
            }
        }

        const bool captureEnabled = !mDesc.captureVideoPath.empty();
        bool captureOk            = true;
        gpu::GpuRenderTargetHandle captureTarget{};
        FfmpegVideoWriter captureWriter{};
        std::vector<common::EntityId> captureCameraEntities{};
        std::size_t captureCameraIndex    = 0u;
        std::uint64_t capturedVideoFrames = 0u;
        if (captureEnabled)
        {
            gpu::GpuDevice *const device                = runtime.getGpuDevice();
            const std::optional<CameraComponent> camera = world.tryGetCamera(presentedCameraEntity);
            if (device == nullptr || !camera.has_value())
            {
                CRESSIM_LOG_ERROR("DebugViewerApp: unable to initialize video capture.\n");
                return false;
            }
            captureCameraEntities      = sortedCameraEntities(world);
            const auto captureCameraIt = std::find(
                captureCameraEntities.begin(), captureCameraEntities.end(), presentedCameraEntity);
            if (captureCameraIt != captureCameraEntities.end())
                captureCameraIndex = static_cast<std::size_t>(
                    std::distance(captureCameraEntities.begin(), captureCameraIt));
            gpu::GpuRenderTargetDesc targetDesc{};
            targetDesc.width            = mDesc.width;
            targetDesc.height           = mDesc.height;
            // Fluid compositing creates array SRVs for the scene target, even
            // when recording a single camera. Match explicit sensor targets.
            targetDesc.arraySize        = 1u;
            targetDesc.layeredRendering = true;
            targetDesc.colorFormat      = Diligent::TEX_FORMAT_RGBA16_FLOAT;
            targetDesc.debugName        = "DebugViewerVideoCapture";
            captureTarget = device->renderTargetSystem().createRenderTarget(targetDesc);
            if (!device->renderTargetSystem().isValidRenderTarget(captureTarget) ||
                !captureWriter.open(mDesc.captureVideoPath, mDesc.width, mDesc.height,
                                    mDesc.captureFps))
            {
                CRESSIM_LOG_ERROR("DebugViewerApp: failed to initialize FFmpeg video capture.\n");
                if (device->renderTargetSystem().isValidRenderTarget(captureTarget))
                    device->renderTargetSystem().destroyRenderTarget(captureTarget);
                return false;
            }
            mPresentedCameraOverrides.emplace(
                presentedCameraEntity,
                CameraOutputSettings{camera->output, camera->outputWidth, camera->outputHeight});
            CameraComponent captureCamera = *camera;
            captureCamera.outputWidth     = mDesc.width;
            captureCamera.outputHeight    = mDesc.height;
            captureCamera.output.mode     = gpu::RenderOutputMode::ExplicitSurface;
            captureCamera.output.binding  = {captureTarget, 0u, 1u};
            world.setCamera(presentedCameraEntity, captureCamera);
        }

        const auto refreshCameraStateFromPresentedEntity = [&](common::EntityId cameraEntity,
                                                               bool captureInitialState) -> bool
        {
            CameraState nextState = cameraState;
            if (!tryLoadCameraPose(world, cameraEntity, nextState))
            {
                return false;
            }

            cameraState = nextState;
            if (captureInitialState)
            {
                initialCameraStates.try_emplace(cameraEntity, nextState);
            }
            return true;
        };

        if (!refreshCameraStateFromPresentedEntity(presentedCameraEntity, true))
        {
            CRESSIM_LOG_ERROR("DebugViewerApp: failed to resolve initial presented camera.");
            return false;
        }

        const auto switchCaptureCamera = [&](common::EntityId nextCamera) -> bool
        {
            restorePresentedCameraOutput(world, presentedCameraEntity);
            const std::optional<CameraComponent> next = world.tryGetCamera(nextCamera);
            if (!next.has_value()) return false;
            mPresentedCameraOverrides.emplace(
                nextCamera,
                CameraOutputSettings{next->output, next->outputWidth, next->outputHeight});
            CameraComponent captureCamera = *next;
            captureCamera.outputWidth     = mDesc.width;
            captureCamera.outputHeight    = mDesc.height;
            captureCamera.output.mode     = gpu::RenderOutputMode::ExplicitSurface;
            captureCamera.output.binding  = {captureTarget, 0u, 1u};
            world.setCamera(nextCamera, captureCamera);
            presentedCameraEntity = nextCamera;
            return refreshCameraStateFromPresentedEntity(nextCamera, true);
        };

        std::uint64_t captureFrameAccumulator = 0u;
        while (!mExitRequested.load())
        {
            if (mDesc.windowEnabled && mWindow != nullptr)
            {
                glfwPollEvents();
                if (glfwWindowShouldClose(mWindow))
                {
                    break;
                }
                if (consumeKeyPress(mDesc.keymap.quit))
                {
                    break;
                }
            }

            const float deltaSeconds = computeDeltaSeconds();
            frame.deltaSeconds       = deltaSeconds;
            frame.timeSeconds += static_cast<double>(deltaSeconds);

            bool captureThisFrame = false;
            if (captureEnabled)
            {
                captureFrameAccumulator += mDesc.captureFps;
                if (captureFrameAccumulator >= mDesc.simulationFps)
                {
                    captureFrameAccumulator -= mDesc.simulationFps;
                    captureThisFrame = true;
                    if (mDesc.captureSwitchIntervalFrames > 0u && capturedVideoFrames > 0u &&
                        capturedVideoFrames % mDesc.captureSwitchIntervalFrames == 0u &&
                        captureCameraEntities.size() > 1u)
                    {
                        captureCameraIndex =
                            (captureCameraIndex + 1u) % captureCameraEntities.size();
                        if (!switchCaptureCamera(captureCameraEntities[captureCameraIndex]))
                        {
                            CRESSIM_LOG_ERROR("DebugViewerApp: failed to switch capture camera.\n");
                            captureOk = false;
                            break;
                        }
                    }
                }
            }

            if (consumeKeyPress(mDesc.keymap.toggleStats))
            {
                mShowStats = !mShowStats;
            }

            if (consumeKeyPress(mDesc.keymap.resetCamera))
            {
                const auto initialStateIt = initialCameraStates.find(presentedCameraEntity);
                if (initialStateIt != initialCameraStates.end())
                {
                    cameraState = initialStateIt->second;
                }
            }
            if (consumeKeyPress(mDesc.keymap.cyclePresentedCameraPrevious))
            {
                const common::EntityId nextEntity =
                    cyclePresentedCamera(world, presentedCameraEntity, -1);
                if (nextEntity != presentedCameraEntity)
                {
                    if (refreshCameraStateFromPresentedEntity(nextEntity, true))
                    {
                        presentedCameraEntity = nextEntity;
                        CRESSIM_LOG_INFO("viewer presenting camera entity=", presentedCameraEntity);
                    }
                }
            }
            if (consumeKeyPress(mDesc.keymap.cyclePresentedCameraNext))
            {
                const common::EntityId nextEntity =
                    cyclePresentedCamera(world, presentedCameraEntity, 1);
                if (nextEntity != presentedCameraEntity)
                {
                    if (refreshCameraStateFromPresentedEntity(nextEntity, true))
                    {
                        presentedCameraEntity = nextEntity;
                        CRESSIM_LOG_INFO("viewer presenting camera entity=", presentedCameraEntity);
                    }
                }
            }
            if (consumeKeyPress(mDesc.keymap.togglePresentedOutputMode))
            {
                if (presentedOutputMode == PresentedOutputMode::Camera)
                {
                    const PresentedExplicitOutputEntry firstOutput =
                        cyclePresentedExplicitOutput(world, {}, 1);
                    if (firstOutput.entityId != common::kInvalidEntityId)
                    {
                        presentedOutputMode     = PresentedOutputMode::ExplicitOutput;
                        presentedExplicitOutput = firstOutput;
                        CRESSIM_LOG_INFO(
                            "viewer presenting explicit output entity=",
                            presentedExplicitOutput.entityId, " source=",
                            static_cast<std::uint32_t>(presentedExplicitOutput.sourceKind));
                    }
                }
                else
                {
                    presentedOutputMode = PresentedOutputMode::Camera;
                    CRESSIM_LOG_INFO("viewer presenting camera entity=", presentedCameraEntity);
                }
            }
            if (consumeKeyPress(mDesc.keymap.cyclePresentedProbePrevious))
            {
                const PresentedExplicitOutputEntry nextOutput =
                    cyclePresentedExplicitOutput(world, presentedExplicitOutput, -1);
                if (nextOutput.entityId != common::kInvalidEntityId)
                {
                    presentedOutputMode     = PresentedOutputMode::ExplicitOutput;
                    presentedExplicitOutput = nextOutput;
                    CRESSIM_LOG_INFO(
                        "viewer presenting explicit output entity=",
                        presentedExplicitOutput.entityId,
                        " source=", static_cast<std::uint32_t>(presentedExplicitOutput.sourceKind));
                }
            }
            if (consumeKeyPress(mDesc.keymap.cyclePresentedProbeNext))
            {
                const PresentedExplicitOutputEntry nextOutput =
                    cyclePresentedExplicitOutput(world, presentedExplicitOutput, 1);
                if (nextOutput.entityId != common::kInvalidEntityId)
                {
                    presentedOutputMode     = PresentedOutputMode::ExplicitOutput;
                    presentedExplicitOutput = nextOutput;
                    CRESSIM_LOG_INFO(
                        "viewer presenting explicit output entity=",
                        presentedExplicitOutput.entityId,
                        " source=", static_cast<std::uint32_t>(presentedExplicitOutput.sourceKind));
                }
            }
            if (!world.isAlive(presentedCameraEntity))
            {
                presentedCameraEntity = cameraBinding.cameraEntity;
                if (!refreshCameraStateFromPresentedEntity(presentedCameraEntity, false))
                {
                    CRESSIM_LOG_ERROR("DebugViewerApp: presented camera entity became invalid.");
                    break;
                }
            }
            if (presentedOutputMode == PresentedOutputMode::ExplicitOutput)
            {
                const auto availableOutputs = sortedPresentedExplicitOutputs(world);
                const bool currentOutputStillAvailable =
                    std::any_of(availableOutputs.begin(), availableOutputs.end(),
                                [&](const PresentedExplicitOutputEntry &entry) noexcept
                                {
                                    return entry.kind == presentedExplicitOutput.kind &&
                                           entry.entityId == presentedExplicitOutput.entityId &&
                                           entry.sourceKind == presentedExplicitOutput.sourceKind;
                                });
                if (!currentOutputStillAvailable)
                {
                    const PresentedExplicitOutputEntry nextOutput =
                        cyclePresentedExplicitOutput(world, presentedExplicitOutput, 1);
                    if (nextOutput.entityId == common::kInvalidEntityId)
                    {
                        presentedOutputMode = PresentedOutputMode::Camera;
                    }
                    presentedExplicitOutput = nextOutput;
                }
            }

            const InputState input = sampleInput();
            applyInputToCamera(cameraState, input, deltaSeconds);

            TransformComponent transform{};
            const std::optional<TransformComponent> existingTransform =
                world.tryGetTransform(presentedCameraEntity);
            if (existingTransform)
            {
                transform = *existingTransform;
            }

            transform.worldTransform.position = cameraState.position;
            transform.worldTransform.rotation =
                cameraOrientationFromYawPitch(cameraState.yawDegrees, cameraState.pitchDegrees);
            world.setTransform(presentedCameraEntity, transform);

            int outputWidth  = static_cast<int>(mDesc.width);
            int outputHeight = static_cast<int>(mDesc.height);
            if (mDesc.windowEnabled && mWindow != nullptr)
            {
                glfwGetFramebufferSize(mWindow, &outputWidth, &outputHeight);
            }

            gpu::GpuPresentationTargetDesc presentationTargetDesc{};
            presentationTargetDesc.width  = static_cast<std::uint32_t>(std::max(outputWidth, 1));
            presentationTargetDesc.height = static_cast<std::uint32_t>(std::max(outputHeight, 1));
            if (mDesc.windowEnabled)
            {
                if (gpu::GpuDevice *const device = runtime.getGpuDevice())
                {
                    gpu::GpuPresentationTargetDesc devicePresentationDesc{};
                    if (device->tryGetPresentationTargetDesc(devicePresentationDesc))
                    {
                        presentationTargetDesc.colorFormat = devicePresentationDesc.colorFormat;
                        presentationTargetDesc.depthFormat = devicePresentationDesc.depthFormat;
                        presentationTargetDesc.hasDepth    = devicePresentationDesc.hasDepth;
                    }
                }

                if (outputOverrideCameraEntity != common::kInvalidEntityId &&
                    (presentedOutputMode != PresentedOutputMode::Camera ||
                     outputOverrideCameraEntity != presentedCameraEntity))
                {
                    restorePresentedCameraOutput(world, outputOverrideCameraEntity);
                    outputOverrideCameraEntity = common::kInvalidEntityId;
                }

                if (presentedOutputMode == PresentedOutputMode::Camera)
                {
                    applyPresentedCameraOutput(world, presentedCameraEntity,
                                               presentationTargetDesc.width,
                                               presentationTargetDesc.height);
                    outputOverrideCameraEntity = presentedCameraEntity;
                }
            }

            graphics::RenderFrameOptions renderOptions = runtime.renderFrameOptions();
            renderOptions.presentedCameraEntity        = presentedCameraEntity;
            renderOptions.presentedExplicitOutput      = std::nullopt;
            renderOptions.presentationTarget           = presentationTargetDesc;
            renderOptions.debugParticles.enabled       = mDesc.enableDebugParticles;
            if (presentedOutputMode == PresentedOutputMode::ExplicitOutput)
            {
                if (presentedExplicitOutput.kind ==
                    PresentedExplicitOutputKind::UltrasoundProbeImage)
                {
                    const engine::UltrasoundProbeResult *probeResult =
                        world.tryGetUltrasoundProbeResult(presentedExplicitOutput.entityId);
                    if (probeResult != nullptr && probeResult->prepared)
                    {
                        gpu::GpuRenderTargetDesc probeTargetDesc{};
                        if (gpu::GpuDevice *const device = runtime.getGpuDevice();
                            device != nullptr &&
                            device->renderTargetSystem().tryGetRenderTargetDesc(
                                probeResult->imageBinding.target, probeTargetDesc) &&
                            probeResult->imageBinding.isValid())
                        {
                            graphics::RenderFrameOptions::PresentedExplicitOutput explicitOutput{};
                            explicitOutput.binding            = probeResult->imageBinding;
                            explicitOutput.binding.layerCount = 1u;
                            explicitOutput.sourceTargetDesc   = probeTargetDesc;
                            explicitOutput.sourceKind         = graphics::RenderFrameOptions::
                                PresentedExplicitOutput::SourceKind::Color;
                            explicitOutput.sourceIsDisplayEncoded = true;
                            renderOptions.presentedExplicitOutput = explicitOutput;
                        }
                        else
                        {
                            presentedOutputMode = PresentedOutputMode::Camera;
                        }
                    }
                    else
                    {
                        presentedOutputMode = PresentedOutputMode::Camera;
                    }
                }
                else if (presentedExplicitOutput.kind == PresentedExplicitOutputKind::CameraProduct)
                {
                    const std::optional<CameraComponent> camera =
                        world.tryGetCamera(presentedExplicitOutput.entityId);
                    if (!camera.has_value() ||
                        (camera->product != CameraComponent::Product::ColorDepth &&
                         camera->product != CameraComponent::Product::Depth &&
                         camera->product != CameraComponent::Product::SegmentationDepth) ||
                        camera->output.mode != gpu::RenderOutputMode::ExplicitSurface ||
                        !camera->output.binding.isValid())
                    {
                        presentedOutputMode = PresentedOutputMode::Camera;
                    }
                    else
                    {
                        gpu::GpuRenderTargetDesc targetDesc{};
                        if (gpu::GpuDevice *const device = runtime.getGpuDevice();
                            device != nullptr &&
                            device->renderTargetSystem().tryGetRenderTargetDesc(
                                camera->output.binding.target, targetDesc))
                        {
                            const bool validSourceKind =
                                presentedExplicitOutput.sourceKind ==
                                        graphics::RenderFrameOptions::PresentedExplicitOutput::
                                            SourceKind::Color
                                    ? (camera->product == CameraComponent::Product::ColorDepth &&
                                       targetDesc.color)
                                    : (presentedExplicitOutput.sourceKind ==
                                               graphics::RenderFrameOptions::
                                                   PresentedExplicitOutput::SourceKind::Segmentation
                                           ? (camera->product ==
                                                  CameraComponent::Product::SegmentationDepth &&
                                              targetDesc.color &&
                                              targetDesc.colorFormat ==
                                                  Diligent::TEX_FORMAT_R32_UINT)
                                           : targetDesc.depth);
                            if (!validSourceKind)
                            {
                                presentedOutputMode = PresentedOutputMode::Camera;
                            }
                            else
                            {
                                graphics::RenderFrameOptions::PresentedExplicitOutput
                                    explicitOutput{};
                                explicitOutput.binding            = camera->output.binding;
                                explicitOutput.binding.layerCount = 1u;
                                explicitOutput.sourceTargetDesc   = targetDesc;
                                explicitOutput.sourceKind = presentedExplicitOutput.sourceKind;
                                explicitOutput.sourceIsDisplayEncoded =
                                    presentedExplicitOutput.sourceKind ==
                                    graphics::RenderFrameOptions::PresentedExplicitOutput::
                                        SourceKind::Segmentation;
                                explicitOutput.nearClip               = camera->nearClip;
                                explicitOutput.farClip                = camera->farClip;
                                renderOptions.presentedExplicitOutput = explicitOutput;
                            }
                        }
                        else
                        {
                            presentedOutputMode = PresentedOutputMode::Camera;
                        }
                    }
                }
                else
                {
                    presentedOutputMode = PresentedOutputMode::Camera;
                }
            }
            runtime.setRenderFrameOptions(renderOptions);

            frame.frameIndex += 1u;

            if (callbacks.beforeTick)
            {
                callbacks.beforeTick(frame, runtime);
            }

            runtime.prepare();
            const bool worldUploadSucceeded = runtime.uploadWorld();
            if (mDesc.stepSimulation && worldUploadSucceeded)
            {
                if (mDesc.accumulateFixedPhysicsSteps)
                {
                    physicsClock.addElapsedTime(frame.deltaSeconds);
                    while (physicsClock.takeStep())
                    {
                        // Keep the render frame ID for device-frame bookkeeping.
                        // Physics and simulation sensors receive a stable dt and
                        // their own elapsed simulation time.
                        auto physicsFrame = frame;
                        physicsFrame.deltaSeconds = physicsStepSeconds;
                        physicsFrame.timeSeconds = physicsClock.simulatedSeconds();
                        if (!runtime.stepPhysics(physicsFrame)) break;
                        (void)runtime.stepSimulationSensors(physicsFrame);
                    }
                }
                else if (runtime.stepPhysics(frame))
                {
                    (void)runtime.stepSimulationSensors(frame);
                }
            }
            runtime.stepVisualSensors(frame);

            // A target can be ended more than once in a visual-sensor step: opaque geometry is
            // rendered first, followed by the fluid composite pass.  Render-target readback
            // requests are fulfilled on the next endRenderTarget() for that target, so queue the
            // request only after all visual passes have completed.  runtime.endFrame() then issues
            // the copy and waits on its fence.
            gpu::GpuRenderTargetReadbackRequest captureRequest{};
            if (captureThisFrame)
            {
                captureRequest =
                    runtime.getGpuDevice()->renderTargetSystem().requestRenderTargetReadback(
                        {captureTarget, 0u, 1u});
                if (captureRequest.id == 0u)
                {
                    CRESSIM_LOG_ERROR("DebugViewerApp: failed to queue video frame readback.\n");
                    captureOk = false;
                    break;
                }
            }
            runtime.endFrame(frame);

            if (captureThisFrame)
            {
                gpu::GpuRenderTargetReadbackEvent captureEvent{};
                std::vector<std::uint8_t> captureRgb;
                const graphics::RenderFrameOptions captureOptions = runtime.renderFrameOptions();
                if (!runtime.getGpuDevice()->renderTargetSystem().tryGetRenderTargetReadback(
                        captureRequest, captureEvent) ||
                    !readbackToRgb(captureEvent, captureOptions.toneMapper, captureOptions.exposure,
                                   captureRgb) ||
                    !captureWriter.write(captureRgb))
                {
                    CRESSIM_LOG_ERROR("DebugViewerApp: failed to encode video frame.\n");
                    captureOk = false;
                    break;
                }
                ++capturedVideoFrames;
            }

            if (callbacks.afterTick)
            {
                callbacks.afterTick(frame, runtime);
            }

            updateWindowTitle(frame.deltaSeconds);

            if (mShowStats && mDesc.statsIntervalFrames > 0 &&
                frame.frameIndex % mDesc.statsIntervalFrames == 0)
            {
                const float fps = frame.deltaSeconds > 0.0f ? (1.0f / frame.deltaSeconds) : 0.0f;
                CRESSIM_LOG_INFO("viewer frame=", frame.frameIndex, " fps=", fps, " camPos=(",
                                 cameraState.position.x, ", ", cameraState.position.y, ", ",
                                 cameraState.position.z, ") yaw=", cameraState.yawDegrees,
                                 " pitch=", cameraState.pitchDegrees,
                                 " speed=", cameraState.moveSpeed);
            }

            if (mDesc.maxFrames > 0 && frame.frameIndex >= mDesc.maxFrames)
            {
                break;
            }
        }

        if (mWindow != nullptr)
        {
            if (mWindowTitleStatsActive)
            {
                glfwSetWindowTitle(mWindow, mDesc.windowTitle.c_str());
            }
            glfwSetInputMode(mWindow, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
        }
        restorePresentedCameraOutput(world, outputOverrideCameraEntity);
        if (captureEnabled)
        {
            restorePresentedCameraOutput(world, presentedCameraEntity);
            if (gpu::GpuDevice *const device = runtime.getGpuDevice(); device != nullptr)
                device->renderTargetSystem().destroyRenderTarget(captureTarget);
            if (!captureWriter.close())
            {
                CRESSIM_LOG_ERROR(
                    "DebugViewerApp: FFmpeg failed while finalizing video capture.\n");
                captureOk = false;
            }
        }
        runtime.setRenderFrameOptions(graphics::RenderFrameOptions{});
        mLookActive = false;
        return captureOk;
    }

    void requestExit()
    {
        mExitRequested.store(true);
    }

    void shutdown()
    {
        if (mWindow != nullptr)
        {
            glfwDestroyWindow(mWindow);
            mWindow = nullptr;
        }
        if (mGlfwInitialized)
        {
            glfwTerminate();
            mGlfwInitialized = false;
        }
        mInitialized                   = false;
        mLookActive                    = false;
        mAccumulatedScrollY            = 0.0;
        mWindowTitleStatsActive        = false;
        mWindowTitleAccumulatedSeconds = 0.0f;
        mWindowTitleAccumulatedFrames  = 0u;
        mPresentedCameraOverrides.clear();
        mKeyIsDown.clear();
    }

private:
    struct InputState
    {
        Diligent::float3 moveDirection{};
        float mouseDeltaX = 0.0f;
        float mouseDeltaY = 0.0f;
        float scrollDelta = 0.0f;
        bool boost        = false;
        bool slow         = false;
    };

    CameraState makeDefaultCameraState(const DebugViewerCameraBinding &cameraBinding) const
    {
        CameraState cameraState{};
        cameraState.moveSpeed =
            clampSpeed(cameraBinding.moveSpeed > 0.0f ? cameraBinding.moveSpeed : mDesc.moveSpeed,
                       mDesc.minMoveSpeed, mDesc.maxMoveSpeed);
        cameraState.inputSensitivity = common::runtime_math::clampPositive(
            cameraBinding.inputSensitivity > 0.0f ? cameraBinding.inputSensitivity
                                                  : mDesc.inputSensitivity,
            0.08f);
        cameraState.speedBoostScale = common::runtime_math::clampPositive(
            cameraBinding.speedBoostScale > 0.0f ? cameraBinding.speedBoostScale
                                                 : mDesc.speedBoostScale,
            1.0f);
        cameraState.speedSlowScale = common::runtime_math::clampPositive(
            cameraBinding.speedSlowScale > 0.0f ? cameraBinding.speedSlowScale
                                                : mDesc.speedSlowScale,
            0.35f);
        return cameraState;
    }

    bool tryLoadCameraPose(engine::World &world, common::EntityId cameraEntity,
                           CameraState &inOutState) const
    {
        if (cameraEntity == common::kInvalidEntityId || !world.isAlive(cameraEntity))
        {
            return false;
        }

        TransformComponent transform{};
        const std::optional<TransformComponent> existingTransform =
            world.tryGetTransform(cameraEntity);
        if (existingTransform)
        {
            transform = *existingTransform;
        }
        else
        {
            world.setTransform(cameraEntity, transform);
        }

        inOutState.position = transform.worldTransform.position;
        yawPitchFromRotation(transform.worldTransform.rotation, inOutState.yawDegrees,
                             inOutState.pitchDegrees);
        inOutState.pitchDegrees = clampPitch(inOutState.pitchDegrees);
        return true;
    }

    void updateWindowTitle(float deltaSeconds)
    {
        if (!mDesc.windowEnabled || mWindow == nullptr)
        {
            return;
        }

        if (!mShowStats)
        {
            if (mWindowTitleStatsActive)
            {
                glfwSetWindowTitle(mWindow, mDesc.windowTitle.c_str());
                mWindowTitleStatsActive = false;
            }
            return;
        }

        mWindowTitleAccumulatedSeconds += deltaSeconds;
        mWindowTitleAccumulatedFrames += 1u;
        if (mWindowTitleAccumulatedSeconds < 0.25f)
        {
            return;
        }

        const float averageFrameSeconds =
            mWindowTitleAccumulatedSeconds /
            static_cast<float>(std::max(mWindowTitleAccumulatedFrames, 1u));
        const float fps = averageFrameSeconds > 0.0f ? (1.0f / averageFrameSeconds) : 0.0f;
        const float frameMilliseconds = averageFrameSeconds * 1000.0f;

        std::ostringstream title;
        title << mDesc.windowTitle << " | " << std::fixed << std::setprecision(1) << fps
              << " FPS | " << std::setprecision(2) << frameMilliseconds << " ms";
        glfwSetWindowTitle(mWindow, title.str().c_str());

        mWindowTitleStatsActive        = true;
        mWindowTitleAccumulatedSeconds = 0.0f;
        mWindowTitleAccumulatedFrames  = 0u;
    }

    void applyPresentedCameraOutput(engine::World &world, common::EntityId cameraEntity,
                                    std::uint32_t width, std::uint32_t height)
    {
        if (cameraEntity == common::kInvalidEntityId)
        {
            return;
        }

        const std::optional<CameraComponent> existing = world.tryGetCamera(cameraEntity);
        if (!existing)
        {
            mPresentedCameraOverrides.erase(cameraEntity);
            return;
        }

        if (mPresentedCameraOverrides.find(cameraEntity) == mPresentedCameraOverrides.end())
        {
            mPresentedCameraOverrides.emplace(
                cameraEntity, CameraOutputSettings{existing->output, existing->outputWidth,
                                                   existing->outputHeight});
        }

        CameraComponent updated = *existing;
        updated.outputWidth     = width;
        updated.outputHeight    = height;
        updated.output.mode     = gpu::RenderOutputMode::ManagedPrimary;
        updated.output.binding  = {};
        world.setCamera(cameraEntity, updated);
    }

    void restorePresentedCameraOutput(engine::World &world, common::EntityId cameraEntity)
    {
        if (cameraEntity == common::kInvalidEntityId)
        {
            return;
        }

        const auto it = mPresentedCameraOverrides.find(cameraEntity);
        if (it == mPresentedCameraOverrides.end())
        {
            return;
        }

        const std::optional<CameraComponent> existing = world.tryGetCamera(cameraEntity);
        if (existing)
        {
            CameraComponent restored = *existing;
            restored.output          = it->second.output;
            restored.outputWidth     = it->second.outputWidth;
            restored.outputHeight    = it->second.outputHeight;
            world.setCamera(cameraEntity, restored);
        }

        mPresentedCameraOverrides.erase(it);
    }

    static void scrollCallback(GLFWwindow *window, double, double yOffset)
    {
        if (window == nullptr)
        {
            return;
        }
        auto *self = static_cast<Impl *>(glfwGetWindowUserPointer(window));
        if (self != nullptr)
        {
            self->mAccumulatedScrollY += yOffset;
        }
    }

public:
    bool isKeyHeld(int key) const
    {
        if (!mDesc.windowEnabled || mWindow == nullptr || key < GLFW_KEY_SPACE ||
            key > GLFW_KEY_LAST || glfwGetWindowAttrib(mWindow, GLFW_FOCUSED) != GLFW_TRUE)
        {
            return false;
        }
        return glfwGetKey(mWindow, key) == GLFW_PRESS;
    }

    ToolGamepadState toolGamepadState() const
    {
        ToolGamepadState result{};
        if (!mDesc.windowEnabled || !mWindow || glfwGetWindowAttrib(mWindow, GLFW_FOCUSED) != GLFW_TRUE)
            return result;
        for (int id = GLFW_JOYSTICK_1; id <= GLFW_JOYSTICK_LAST; ++id)
        {
            GLFWgamepadstate state{};
            if (!glfwGetGamepadState(id, &state)) continue;
            result.connected = true; result.device = id;
            result.leftX = state.axes[GLFW_GAMEPAD_AXIS_LEFT_X];
            result.leftY = state.axes[GLFW_GAMEPAD_AXIS_LEFT_Y];
            result.rightX = state.axes[GLFW_GAMEPAD_AXIS_RIGHT_X];
            result.rightY = state.axes[GLFW_GAMEPAD_AXIS_RIGHT_Y];
            result.leftTrigger = (state.axes[GLFW_GAMEPAD_AXIS_LEFT_TRIGGER]+1.f)*.5f;
            result.rightTrigger = (state.axes[GLFW_GAMEPAD_AXIS_RIGHT_TRIGGER]+1.f)*.5f;
            result.close = state.buttons[GLFW_GAMEPAD_BUTTON_LEFT_BUMPER] == GLFW_PRESS;
            result.open = state.buttons[GLFW_GAMEPAD_BUTTON_RIGHT_BUMPER] == GLFW_PRESS;
            result.precision = state.buttons[GLFW_GAMEPAD_BUTTON_A] == GLFW_PRESS;
            return result;
        }
        return result;
    }

    bool consumeKeyPress(int key)
    {
        if (!mDesc.windowEnabled || mWindow == nullptr || key < 0)
        {
            return false;
        }

        const bool down    = glfwGetKey(mWindow, key) == GLFW_PRESS;
        const bool wasDown = mKeyIsDown[key];
        mKeyIsDown[key]    = down;
        return down && !wasDown;
    }

private:
    bool isKeyDown(int primary, int secondary = -1) const
    {
        if (!mDesc.windowEnabled || mWindow == nullptr)
        {
            return false;
        }
        if (isPressed(mWindow, primary))
        {
            return true;
        }
        return secondary >= 0 && isPressed(mWindow, secondary);
    }

    float computeDeltaSeconds()
    {
        if (mDesc.useFixedTimestep || !mDesc.windowEnabled)
        {
            return std::max(1.0f / 240.0f, std::min(mDesc.fixedDeltaSeconds, 0.1f));
        }

        const auto now                              = std::chrono::steady_clock::now();
        const std::chrono::duration<double> elapsed = now - mLastTickTime;
        mLastTickTime                               = now;
        const float dt                              = static_cast<float>(elapsed.count());
        return std::max(1.0f / 240.0f, std::min(dt, 0.1f));
    }

    InputState sampleInput()
    {
        InputState out{};

        if (!mDesc.windowEnabled || mWindow == nullptr)
        {
            return out;
        }

        out.moveDirection.x += isKeyDown(mDesc.keymap.moveRight) ? 1.0f : 0.0f;
        out.moveDirection.x -= isKeyDown(mDesc.keymap.moveLeft) ? 1.0f : 0.0f;
        out.moveDirection.y += isKeyDown(mDesc.keymap.moveUp) ? 1.0f : 0.0f;
        out.moveDirection.y -= isKeyDown(mDesc.keymap.moveDown) ? 1.0f : 0.0f;
        out.moveDirection.z += isKeyDown(mDesc.keymap.moveForward) ? 1.0f : 0.0f;
        out.moveDirection.z -= isKeyDown(mDesc.keymap.moveBackward) ? 1.0f : 0.0f;

        out.boost = isKeyDown(mDesc.keymap.speedBoostPrimary, mDesc.keymap.speedBoostSecondary);
        out.slow  = isKeyDown(mDesc.keymap.speedSlowPrimary, mDesc.keymap.speedSlowSecondary);

        const bool lookDown = (glfwGetMouseButton(mWindow, mDesc.keymap.lookButton) == GLFW_PRESS);
        if (lookDown && !mLookActive)
        {
            mLookActive = true;
            glfwSetInputMode(mWindow, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
            if (glfwRawMouseMotionSupported() == GLFW_TRUE)
            {
                glfwSetInputMode(mWindow, GLFW_RAW_MOUSE_MOTION, GLFW_TRUE);
            }
            glfwGetCursorPos(mWindow, &mLastCursorX, &mLastCursorY);
        }
        else if (!lookDown && mLookActive)
        {
            mLookActive = false;
            glfwSetInputMode(mWindow, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
            if (glfwRawMouseMotionSupported() == GLFW_TRUE)
            {
                glfwSetInputMode(mWindow, GLFW_RAW_MOUSE_MOTION, GLFW_FALSE);
            }
        }

        if (mLookActive)
        {
            double cursorX = mLastCursorX;
            double cursorY = mLastCursorY;
            glfwGetCursorPos(mWindow, &cursorX, &cursorY);
            out.mouseDeltaX = static_cast<float>(cursorX - mLastCursorX);
            out.mouseDeltaY = static_cast<float>(cursorY - mLastCursorY);
            mLastCursorX    = cursorX;
            mLastCursorY    = cursorY;
        }

        out.scrollDelta     = static_cast<float>(mAccumulatedScrollY);
        mAccumulatedScrollY = 0.0;
        return out;
    }

    void applyInputToCamera(CameraState &camera, const InputState &input, float deltaSeconds) const
    {
        if (input.scrollDelta != 0.0f)
        {
            const float factor = std::max(0.1f, 1.0f + input.scrollDelta * mDesc.wheelSpeedScale);
            camera.moveSpeed =
                clampSpeed(camera.moveSpeed * factor, mDesc.minMoveSpeed, mDesc.maxMoveSpeed);
        }

        camera.yawDegrees += input.mouseDeltaX * camera.inputSensitivity;
        camera.pitchDegrees -= input.mouseDeltaY * camera.inputSensitivity;
        camera.pitchDegrees = clampPitch(camera.pitchDegrees);

        const Diligent::QuaternionF orientation =
            cameraOrientationFromYawPitch(camera.yawDegrees, camera.pitchDegrees);
        const Diligent::float3 forward = common::runtime_math::safeNormalize(
            rotateVector(orientation, {0.0f, 0.0f, 1.0f}), Diligent::float3{0.0f, 0.0f, 1.0f});
        const Diligent::float3 right = common::runtime_math::safeNormalize(
            rotateVector(orientation, {1.0f, 0.0f, 0.0f}), Diligent::float3{1.0f, 0.0f, 0.0f});
        const Diligent::float3 worldUp{0.0f, 1.0f, 0.0f};

        Diligent::float3 worldDirection = right * input.moveDirection.x +
                                          worldUp * input.moveDirection.y +
                                          forward * input.moveDirection.z;
        worldDirection                  = common::runtime_math::safeNormalize(worldDirection);

        float movementSpeed = camera.moveSpeed;
        if (input.boost)
        {
            movementSpeed *= camera.speedBoostScale;
        }
        if (input.slow)
        {
            movementSpeed *= camera.speedSlowScale;
        }

        camera.position = camera.position + worldDirection * (movementSpeed * deltaSeconds);
    }

private:
    DebugViewerAppDesc mDesc{};
    GLFWwindow *mWindow                         = nullptr;
    bool mInitialized                           = false;
    bool mGlfwInitialized                       = false;
    bool mShowStats                             = true;
    bool mWindowTitleStatsActive                = false;
    bool mLookActive                            = false;
    double mLastCursorX                         = 0.0;
    double mLastCursorY                         = 0.0;
    double mAccumulatedScrollY                  = 0.0;
    float mWindowTitleAccumulatedSeconds        = 0.0f;
    std::uint32_t mWindowTitleAccumulatedFrames = 0u;
    std::unordered_map<common::EntityId, CameraOutputSettings> mPresentedCameraOverrides;
    std::unordered_map<int, bool> mKeyIsDown;
    std::chrono::steady_clock::time_point mLastTickTime{};
    std::atomic<bool> mExitRequested{false};
};

DebugViewerApp::DebugViewerApp() : mImpl(std::make_unique<Impl>()) {}

DebugViewerApp::~DebugViewerApp() = default;

DebugViewerApp::DebugViewerApp(DebugViewerApp &&) noexcept            = default;
DebugViewerApp &DebugViewerApp::operator=(DebugViewerApp &&) noexcept = default;

bool DebugViewerApp::initialize(DebugViewerAppDesc desc, engine::RuntimeConfig &inOutRuntimeConfig)
{
    return mImpl->initialize(std::move(desc), inOutRuntimeConfig);
}

bool DebugViewerApp::run(engine::Runtime &runtime, DebugViewerCameraBinding camera,
                         DebugViewerCallbacks callbacks)
{
    return mImpl->run(runtime, camera, std::move(callbacks));
}

bool DebugViewerApp::consumeKeyPress(int key)
{
    return mImpl->consumeKeyPress(key);
}

bool DebugViewerApp::isKeyHeld(int key) const
{
    return mImpl->isKeyHeld(key);
}

ToolGamepadState DebugViewerApp::toolGamepadState() const
{
    return mImpl->toolGamepadState();
}

void DebugViewerApp::requestExit()
{
    mImpl->requestExit();
}

void DebugViewerApp::shutdown()
{
    mImpl->shutdown();
}

} // namespace cressim::neo::viewer
