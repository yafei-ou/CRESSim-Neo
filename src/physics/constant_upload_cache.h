#pragma once

#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace cressim::neo::physics
{
// Dynamic uniform allocations survive Flush(), but expire at FinishFrame().
// Cache only the latest upload to each buffer in the same device context/frame.
class ConstantUploadCache
{
public:
    bool contains(const void *context, std::uint64_t frame, const void *buffer, const void *data,
                  std::size_t size) const
    {
        const auto found = mEntries.find(buffer);
        if (found == mEntries.end())
            return false;
        const auto &entry = found->second;
        return entry.context == context && entry.frame == frame && entry.bytes.size() == size &&
               std::memcmp(entry.bytes.data(), data, size) == 0;
    }

    // Call only after a successful upload; a failed Map must never mark data current.
    void record(const void *context, std::uint64_t frame, const void *buffer, const void *data,
                std::size_t size)
    {
        auto &entry = mEntries[buffer];
        entry.context = context;
        entry.frame = frame;
        const auto *bytes = static_cast<const unsigned char *>(data);
        entry.bytes.assign(bytes, bytes + size);
    }

    void clear() { mEntries.clear(); }

private:
    struct Entry
    {
        const void *context = nullptr;
        std::uint64_t frame = 0;
        std::vector<unsigned char> bytes;
    };
    std::unordered_map<const void *, Entry> mEntries;
};
} // namespace cressim::neo::physics
