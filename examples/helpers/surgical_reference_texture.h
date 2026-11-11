#pragma once

#include "DiligentEngine/DiligentCore/Common/interface/RefCntAutoPtr.hpp"
#include "DiligentEngine/DiligentTools/TextureLoader/interface/Image.h"
#include "graphics/render_resource_manager.h"
#include <filesystem>
#include <stdexcept>

namespace cressim::neo::examples::helpers
{
inline graphics::TextureResourceDesc loadSurgicalReferenceTexture(const std::filesystem::path &path)
{
    Diligent::RefCntAutoPtr<Diligent::Image> image;
    Diligent::CreateImageFromFile(path.string().c_str(), &image, nullptr);
    if (!image) throw std::runtime_error("Cannot load surgical tissue texture: " + path.string());
    const auto &desc = image->GetDesc();
    if (desc.ComponentType != Diligent::VT_UINT8 || desc.NumComponents < 3 ||
        desc.NumComponents > 4 || !desc.Width || !desc.Height || !image->GetData())
        throw std::runtime_error("Surgical texture must be an RGB/RGBA byte image");
    graphics::TextureResourceDesc texture;
    texture.debugName  = "SurgicalReference." + path.stem().string();
    texture.width      = desc.Width;
    texture.height     = desc.Height;
    texture.colorSpace = graphics::TextureColorSpace::Srgb;
    texture.pixelData.resize(static_cast<std::size_t>(desc.Width) * desc.Height * 4, 255);
    const auto *pixels = image->GetData()->GetConstDataPtr<std::uint8_t>();
    for (unsigned y = 0; y < desc.Height; ++y)
        for (unsigned x = 0; x < desc.Width; ++x)
            for (unsigned c = 0; c < 3; ++c)
                texture.pixelData[(static_cast<std::size_t>(y) * desc.Width + x) * 4 + c] =
                    pixels[static_cast<std::size_t>(y) * desc.RowStride + x * desc.NumComponents +
                           c];
    return texture;
}
} // namespace cressim::neo::examples::helpers
